#!/bin/bash
# Launch full dual-GPU fleet: 9B + 27B
# Usage: ./launch_fleet.sh [--background]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BG=${1:-""}

echo "============================================"
echo "  Swarm vLLM Fleet — Dual GPU Launch"
echo "============================================"
echo ""

# Check if ports are already in use
for port in 8081 8082; do
    if curl -s "http://localhost:$port/health" > /dev/null 2>&1; then
        echo "[WARN] Port $port already has a server running"
        curl -s "http://localhost:$port/v1/models" 2>/dev/null | python3 -m json.tool 2>/dev/null || true
        echo ""
    fi
done

if [ "$BG" = "--background" ]; then
    echo "Launching in background..."
    nohup "$SCRIPT_DIR/launch_9b.sh" > /tmp/vllm_9b.log 2>&1 &
    echo "  9B PID: $!"
    nohup "$SCRIPT_DIR/launch_27b.sh" > /tmp/vllm_27b.log 2>&1 &
    echo "  27B PID: $!"
    echo ""
    echo "Logs: /tmp/vllm_9b.log, /tmp/vllm_27b.log"
    echo ""
    echo "Waiting for servers to start..."
    for i in $(seq 1 60); do
        sleep 2
        ok=0
        curl -s http://localhost:8081/health > /dev/null 2>&1 && ok=$((ok+1))
        curl -s http://localhost:8082/health > /dev/null 2>&1 && ok=$((ok+1))
        if [ $ok -eq 2 ]; then
            echo ""
            echo "Both servers UP!"
            echo ""
            nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.draw --format=csv,noheader
            echo ""
            curl -s http://localhost:8081/v1/models | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'  :8081 -> {d[\"data\"][0][\"id\"]}')" 2>/dev/null
            curl -s http://localhost:8082/v1/models | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'  :8082 -> {d[\"data\"][0][\"id\"]}')" 2>/dev/null
            exit 0
        fi
        printf "."
    done
    echo ""
    echo "[ERROR] Timeout waiting for servers. Check logs."
    exit 1
else
    echo "Use --background to launch both in background"
    echo "Or launch individually:"
    echo "  $SCRIPT_DIR/launch_9b.sh"
    echo "  $SCRIPT_DIR/launch_27b.sh"
fi
