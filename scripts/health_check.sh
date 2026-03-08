#!/bin/bash
# Quick fleet health check
# Usage: ./health_check.sh [host]

HOST=${1:-localhost}

echo "=== Swarm vLLM Fleet Health ==="
echo ""

for port in 8081 8082; do
    echo "--- :$port ---"
    health=$(curl -s -o /dev/null -w "%{http_code}" "http://$HOST:$port/health" 2>/dev/null)
    if [ "$health" = "200" ]; then
        model=$(curl -s "http://$HOST:$port/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
        echo "  Status: UP"
        echo "  Model:  $model"
    else
        echo "  Status: DOWN (HTTP $health)"
    fi
    echo ""
done

echo "--- GPUs ---"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader 2>/dev/null || echo "  nvidia-smi not available"
