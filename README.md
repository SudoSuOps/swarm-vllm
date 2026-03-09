# swarm-vllm

**vLLM 0.17.0 deployment for the Swarm & Bee dual-GPU fleet.**

Serves Qwen3.5 text-only fine-tunes (SwarmCurator-9B + SwarmCurator-27B) via vLLM with continuous batching, native Blackwell SM120 support, and OpenAI-compatible API.

## The Problem

llama-server was compiled with `CMAKE_CUDA_ARCHITECTURES=86` — it could not use the RTX PRO 6000 Blackwell (SM120) natively. Generation was sequential: one request per GPU at a time. ~140 pairs/hour combined.

## The Win

| Metric | llama-server (before) | vLLM 0.17.0 (after) |
|--------|----------------------|---------------------|
| **Blackwell support** | sm_86 only (emulated) | sm_120 native |
| **Batching** | Sequential (1 req/GPU) | Continuous batching |
| **9B throughput** | ~46 tok/s | **165 tok/s** (4 concurrent) |
| **27B throughput** | ~23 tok/s | **88 tok/s** (4 concurrent) |
| **Combined aggregate** | ~68 tok/s | **253 tok/s** |
| **Pairs/hour** | ~140 | **~1,740** (projected) |
| **27B precision** | Q8_0 GGUF (lossy) | bf16 native (zero loss) |
| **Idle power** | ~80W combined | ~51W combined |

**3.6x throughput from concurrent batching alone.** Native Blackwell kernels add further gains.

## Hardware

```
GPU 0: NVIDIA RTX PRO 4500 Blackwell (32GB, sm_120)
GPU 1: NVIDIA RTX PRO 6000 Blackwell (96GB, sm_120)
CPU:   Intel Xeon w9-3475X 36C/72T
RAM:   256GB DDR5
NVMe:  3.6TB (2.9TB free)
```

## Models

| Model | Base | Parameters | Training | Location |
|-------|------|-----------|----------|----------|
| **SwarmCurator-9B** | Qwen3.5-9B | 9B (bf16, 23.5GB) | 46K pairs, 414 steps, loss 0.707 | GPU 0 `:8081` |
| **SwarmCurator-27B** | Qwen3.5-27B Dense | 27B (bf16, 52GB) | 62K pairs, 1000 steps, loss 0.477 | GPU 1 `:8082` |

Both trained with Unsloth bf16 LoRA r=64 on CRE, medical, aviation, ops, and signal data.

## Quick Start

### 1. Fix merged model config (one-time)

Unsloth's merge strips `vision_config` from Qwen3.5 models. vLLM needs it because Qwen3.5 uses `Qwen3_5ForConditionalGeneration` (VL architecture) even for text-only fine-tunes.

```bash
# Fix 9B config
python3 scripts/fix_vision_config.py /path/to/swarmcurator-9b/merged/ --base Qwen/Qwen3.5-9B

# Fix 27B config
python3 scripts/fix_vision_config.py /path/to/swarmcurator-27b/merged/ --base Qwen/Qwen3.5-27B
```

Or manually: copy the `vision_config` section from the base model's `config.json` into your merged model's `config.json`. The critical field is `out_hidden_size` — it must match the text model's `hidden_size` (4096 for 9B, 5120 for 27B).

### 2. Launch fleet

```bash
# GPU 0 — SwarmCurator-9B (3090 Ti, 24GB)
./launch_9b.sh

# GPU 1 — SwarmCurator-27B (Blackwell, 96GB)
./launch_27b.sh
```

### 3. Verify

```bash
# Check models
curl http://localhost:8081/v1/models
curl http://localhost:8082/v1/models

# Test generation
curl -X POST http://localhost:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"swarmcurator-9b","messages":[{"role":"user","content":"Analyze a 50K sqft warehouse at $8.50 NNN"}],"max_tokens":512}'

# Benchmark
python3 scripts/benchmark.py
```

## Launch Scripts

### `launch_9b.sh` — RTX PRO 4500 Blackwell (32GB)

```bash
#!/bin/bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
python3 -m vllm.entrypoints.openai.api_server \
  --model /data2/swarmcurator-9b-p2/merged/ \
  --port 8081 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.95 \
  --served-model-name swarmcurator-9b \
  --limit-mm-per-prompt '{"image": 0}' \
  --skip-mm-profiling \
  --enforce-eager
```

### `launch_27b.sh` — RTX PRO 6000 Blackwell (96GB)

```bash
#!/bin/bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
python3 -m vllm.entrypoints.openai.api_server \
  --model /data2/swarmcurator-27b/merged/ \
  --port 8082 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --served-model-name swarmcurator-27b \
  --limit-mm-per-prompt '{"image": 0}' \
  --skip-mm-profiling \
  --enforce-eager
```

## Critical Flags Explained

| Flag | Why |
|------|-----|
| `--skip-mm-profiling` | **Required.** Text-only fine-tunes have visual encoder weights but can't run visual profiling forward pass. Without this, vLLM crashes on `PatchEmbed.forward()` with reshape error. |
| `--enforce-eager` | **Required.** Qwen3.5's GDN (Gated Delta Network) hybrid attention uses `causal_conv1d` which has a cache sizing bug during CUDA graph warmup. Eager mode bypasses this. |
| `--limit-mm-per-prompt '{"image": 0}'` | Tells vLLM no multimodal inputs will be sent. Prevents visual encoder allocation overhead. |
| `--max-model-len 8192` | 9B on 32GB GPU has headroom for 8K context (model is 23.5GB bf16, leaving ~8GB for KV cache). 27B on 96GB can also use 8192. |
| `--gpu-memory-utilization 0.90` | Maximize KV cache allocation. 9B on 32GB can use 0.90, 27B on 96GB can use 0.90 (plenty of headroom). |

## The Qwen3.5 Vision Config Fix

### Why it's needed

Qwen3.5 models use `Qwen3_5ForConditionalGeneration` architecture (the VL variant) even for text-only fine-tunes. The model has:
- 426 language model weights
- 333 visual encoder weights
- 15 MTP (multi-token prediction) weights

When Unsloth merges a LoRA fine-tune, it preserves all weights but **drops the `vision_config`** from `config.json`. Without it, vLLM uses default visual dimensions, causing shape mismatches during weight loading.

### What to set

Copy `vision_config` from the **base model** (e.g., `Qwen/Qwen3.5-9B`) into your merged `config.json`:

```json
{
  "vision_config": {
    "deepstack_visual_indexes": [],
    "depth": 27,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "model_type": "qwen3_5",
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 4096,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2
  }
}
```

**Critical:** `out_hidden_size` must match the text model's `hidden_size`:
- 9B: `out_hidden_size: 4096`
- 27B: `out_hidden_size: 5120`

### Common errors without the fix

| Error | Cause |
|-------|-------|
| `AssertionError` at `linear.py:1480` (shape mismatch, 75% loaded) | Missing or wrong `vision_config` — merger layer dimensions wrong |
| `RuntimeError: shape '[40960, -1, 2, 16, 16]'` | Wrong `out_hidden_size` or missing `deepstack_visual_indexes: []` |
| `Qwen3_5ForCausalLM not in registry` | Can't use text-only architecture — vLLM only has VL variant |
| `GGUF model with architecture qwen35 is not supported` | vLLM's GGUF loader doesn't support Qwen3.5 yet — use HF safetensors |

## Benchmarks

Run on swarmrails (2026-03-08), vLLM 0.17.0, PyTorch 2.10.0+cu128:

```
============================================================
vLLM THROUGHPUT BENCHMARK — 4 requests x 512 max_tokens
============================================================
  9B (RTX PRO 4500)   | Sequential     |  44.8s | 2048 tok |  45.7 tok/s
  9B (RTX PRO 4500)   | Concurrent x4  |  12.4s | 2048 tok | 164.8 tok/s

  27B (Blackwell) | Sequential     |  90.8s | 2048 tok |  22.6 tok/s
  27B (Blackwell) | Concurrent x4  |  23.3s | 2048 tok |  87.9 tok/s
============================================================
3.6x throughput gain from continuous batching
Combined concurrent aggregate: 252.7 tok/s
```

## Architecture Notes

### Qwen3.5 GDN (Gated Delta Networks)

Qwen3.5 uses a hybrid attention architecture:
- **75% of layers**: GDN (linear attention) — `linear_attn` modules with `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`
- **25% of layers**: Standard self-attention — `self_attn` with `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **Block pattern**: 3x GDN + 1x Standard Attention (repeating)

vLLM packs GDN weights:
- `in_proj_qkv` + `in_proj_z` → `in_proj_qkvz`
- `in_proj_b` + `in_proj_a` → `in_proj_ba`

### Weight distribution (9B merged)

```
Shard 1: 193 weights (language model layers 0-15 dense)
Shard 2: 193 weights (language model layers 16-31 dense)
Shard 3:  63 weights (language model in_proj_qkv only)
Shard 4: 645 weights (language model GDN params + all 333 visual weights)
```

## OpenAI Gateway (api.swarmandbee.ai)

The `openai_server/` module is a FastAPI gateway that sits in front of vLLM, adding auth, logging, model routing, and Together.ai fallback.

```bash
# Start gateway on port 4000
cd /data2/swarm-vllm
SWARM_API_KEYS=sk_swarm_internal_dev python3 -m openai_server.server --port 4000

# Test locally
curl http://localhost:4000/v1/models

# Test inference
curl -X POST http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer sk_swarm_internal_dev" \
  -H "Content-Type: application/json" \
  -d '{"model":"swarm/curator-9b","messages":[{"role":"user","content":"What is a cap rate?"}]}'
```

Public access via Cloudflare Tunnel: `https://inference.swarmandbee.ai/v1/chat/completions`
Full API surface via CF Worker: `https://api.swarmandbee.ai/v1/chat/completions`

## Cook Pipeline Integration

The cook pipeline (`cook_signal_orders.py`) uses OpenAI-compatible `/v1/chat/completions` — same API as llama-server. Key changes for vLLM:

1. **Model name resolution**: vLLM validates model names (llama-server ignores them). `MODEL_NAMES` dict maps URLs to served names.
2. **Concurrent mode**: `--vllm --workers 4` enables `ThreadPoolExecutor` inside `grind_order()` for parallel pair generation.
3. **Same ports**: 9B on `:8081`, 27B on `:8082` — zero endpoint changes.

```bash
# Cook with vLLM concurrent mode (4 workers per GPU)
python3 data/cook_signal_orders.py --host swarmrails --vllm --workers 4 --all

# Sequential mode (backward compatible with llama-server)
python3 data/cook_signal_orders.py --host swarmrails --all
```

## Requirements

- **vLLM**: 0.17.0+
- **PyTorch**: 2.10.0+ with CUDA 12.8 (for SM120 Blackwell support)
- **Python**: 3.12+
- **GPU**: Any NVIDIA GPU with 24GB+ VRAM (SM86+ recommended)

```bash
pip install vllm==0.17.0
```

## Troubleshooting

### Model won't load (shape mismatch)
Run `scripts/fix_vision_config.py` on the merged model directory. See "The Qwen3.5 Vision Config Fix" above.

### OOM on 24GB GPU
Reduce `--max-model-len` (try 2048) or increase `--gpu-memory-utilization` to 0.97.

### `causal_conv1d` assertion error
Add `--enforce-eager` to disable CUDA graph capture. This is a known issue with GDN layers in vLLM 0.17.0.

### Slow startup
First launch compiles kernels (~60s). Subsequent launches are faster due to caching.

### Old clients sending `"model": "local"`
vLLM returns 404 for unknown model names. Update client code to use the served model name (`swarmcurator-9b` or `swarmcurator-27b`).

## License

MIT

## Links

- **Swarm & Bee**: [swarmandbee.ai](https://swarmandbee.ai)
- **vLLM**: [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)
- **Qwen3.5**: [huggingface.co/Qwen](https://huggingface.co/Qwen)
