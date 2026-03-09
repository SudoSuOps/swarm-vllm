"""
JSONL request logging for the Swarm OpenAI gateway.
Every request logged with full context — training-ready for router v3.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_DIR = Path(os.getenv("SWARM_LOG_DIR", "/data2/swarm_api/logs"))


def _ensure_dir():
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def log_request(
    *,
    model: str,
    messages: list[dict] | None = None,
    response_text: str = "",
    usage: dict | None = None,
    latency_ms: float = 0,
    backend: str = "",
    api_key_name: str = "",
    status: int = 200,
    error: str = "",
    stream: bool = False,
):
    """Append a request record to today's JSONL log."""
    _ensure_dir()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    log_file = LOG_DIR / f"openai_gateway_{today}.jsonl"

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "backend": backend,
        "stream": stream,
        "status": status,
        "latency_ms": round(latency_ms, 1),
        "key": api_key_name,
        "usage": usage or {},
        "error": error,
    }

    # Include messages for training data (prompt + response)
    if messages:
        record["messages"] = messages
    if response_text:
        record["response"] = response_text[:2000]  # cap logged response

    try:
        with open(log_file, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass  # never crash the gateway over a log write
