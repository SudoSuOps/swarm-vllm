"""
Swarm model registry — config-driven routing to vLLM backends.
Add new models by adding entries to MODELS dict. No code changes needed.
"""

import os

# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------
# Each entry maps a public model ID to a vLLM backend.
#   backend  : base URL of the vLLM instance (no trailing slash)
#   model    : model name as registered in vLLM (--served-model-name)
#   owned_by : organization identifier for /v1/models response
#   vertical : domain specialty (for logging / routing metadata)

MODELS = {
    "swarm/curator-27b": {
        "backend": os.getenv("VLLM_27B_URL", "http://localhost:8082"),
        "model": "swarmcurator-27b",
        "owned_by": "swarm-and-bee",
        "vertical": "general",
        "context_window": 262144,
        "description": "SwarmCurator 27B — strategic intelligence, quality gating, cross-vertical analysis",
    },
    "swarm/curator-9b": {
        "backend": os.getenv("VLLM_9B_URL", "http://localhost:8081"),
        "model": "swarmcurator-9b",
        "owned_by": "swarm-and-bee",
        "vertical": "general",
        "context_window": 262144,
        "description": "SwarmCurator 9B — operations, signal analysis, cook planning",
    },
}

# Together.ai fallback (used when local vLLM is unreachable)
FALLBACK_URL = os.getenv("TOGETHER_API_URL", "https://api.together.xyz/v1")
FALLBACK_KEY = os.getenv("TOGETHER_API_KEY", "")
FALLBACK_MODEL = os.getenv("TOGETHER_FALLBACK_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507-tput")


def get_backend(model_id: str) -> dict | None:
    """Resolve a public model ID to its backend config. Returns None if unknown."""
    return MODELS.get(model_id)


def list_models() -> list[dict]:
    """Return OpenAI-compatible model list."""
    return [
        {
            "id": model_id,
            "object": "model",
            "created": 1741400000,  # 2025-03-07 approx
            "owned_by": cfg["owned_by"],
        }
        for model_id, cfg in MODELS.items()
    ]
