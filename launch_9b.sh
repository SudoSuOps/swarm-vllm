#!/bin/bash
# SwarmCurator-9B on RTX PRO 4500 Blackwell (32GB, sm_120)
# vLLM 0.17.0 — OpenAI-compatible API on :8081

set -euo pipefail

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}

MODEL=${MODEL_PATH:-/data2/swarmcurator-9b-p2/merged/}
PORT=${PORT:-8081}
MODEL_NAME=${MODEL_NAME:-swarmcurator-9b}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
GPU_MEM=${GPU_MEM:-0.95}

echo "=== SwarmCurator-9B ==="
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
