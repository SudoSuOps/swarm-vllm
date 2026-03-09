#!/usr/bin/env bash
# Swarm OpenAI Gateway — start script
# Deploy on swarmrails alongside vLLM instances
#
# Usage:
#   ./start.sh                  # foreground
#   ./start.sh --daemon         # background with nohup
#
# Environment:
#   VLLM_9B_URL    (default: http://localhost:8081)
#   VLLM_27B_URL   (default: http://localhost:8082)
#   TOGETHER_API_KEY (optional — enables fallback)
#   SWARM_API_KEYS   (comma-separated keys for quick testing)
#   SWARM_INTERNAL_KEY (default: sk_swarm_internal_dev)
#   SWARM_LOG_DIR    (default: /data2/swarm_api/logs)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

PORT="${SWARM_GATEWAY_PORT:-4000}"
HOST="${SWARM_GATEWAY_HOST:-0.0.0.0}"

if [[ "${1:-}" == "--daemon" ]]; then
    mkdir -p /data2/swarm_api/logs
    nohup python3 -m openai_server.server --host "$HOST" --port "$PORT" \
        > /data2/swarm_api/logs/gateway.log 2>&1 &
    echo "Swarm OpenAI Gateway started on $HOST:$PORT (PID: $!)"
    echo "Logs: /data2/swarm_api/logs/gateway.log"
else
    python3 -m openai_server.server --host "$HOST" --port "$PORT"
fi
