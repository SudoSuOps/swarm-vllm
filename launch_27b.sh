#!/bin/bash
# SwarmCurator-27B on RTX PRO 6000 Blackwell (96GB, sm_120)
# vLLM 0.17.0 — OpenAI-compatible API on :8082

set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU_ID:-1}

MODEL=${MODEL_PATH:-/data2/swarmcurator-27b/merged/}
PORT=${PORT:-8082}
MODEL_NAME=${MODEL_NAME:-swarmcurator-27b}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
GPU_MEM=${GPU_MEM:-0.90}

echo "=== SwarmCurator-27B ==="
echo "  Model:    $MODEL"
echo "  Port:     $PORT"
echo "  Name:     $MODEL_NAME"
echo "  Context:  $MAX_MODEL_LEN"
echo "  GPU mem:  $GPU_MEM"
echo "  GPU:      CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo ""

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM" \
  --served-model-name "$MODEL_NAME" \
  --limit-mm-per-prompt '{"image": 0}' \
  --skip-mm-profiling \
  --enforce-eager
