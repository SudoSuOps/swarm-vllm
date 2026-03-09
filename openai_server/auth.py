"""
API key validation for the Swarm OpenAI gateway.

Keys use the format: sk_swarm_{tier}_{random}
Tiers: free, curator, full, enterprise

For MVP, keys are loaded from a local JSON file or env var.
Production will check Supabase or R2.
"""

import json
import os
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Key store
# ---------------------------------------------------------------------------
# Keys file: JSON array of {"key": "sk_swarm_...", "tier": "...", "name": "..."}
# Or set SWARM_API_KEYS as comma-separated list for quick testing.

_KEYS_FILE = Path(os.getenv("SWARM_KEYS_FILE", "/data2/swarm_api/keys.json"))
_ENV_KEYS = os.getenv("SWARM_API_KEYS", "")
_INTERNAL_KEY = os.getenv("SWARM_INTERNAL_KEY", "sk_swarm_internal_dev")
_keys_cache: dict[str, dict] = {}
_cache_ts: float = 0


def _load_keys() -> dict[str, dict]:
    """Load keys from file or env. Caches for 60s."""
    global _keys_cache, _cache_ts
    if time.time() - _cache_ts < 60 and _keys_cache:
        return _keys_cache

    keys = {}

    # Always allow internal dev key
    keys[_INTERNAL_KEY] = {"tier": "enterprise", "name": "internal"}

    # From env
    if _ENV_KEYS:
        for k in _ENV_KEYS.split(","):
            k = k.strip()
            if k:
                keys[k] = {"tier": "full", "name": "env"}

    # From file
    if _KEYS_FILE.exists():
        try:
            data = json.loads(_KEYS_FILE.read_text())
            for entry in data:
                keys[entry["key"]] = {"tier": entry.get("tier", "free"), "name": entry.get("name", "")}
        except (json.JSONDecodeError, KeyError):
            pass

    _keys_cache = keys
    _cache_ts = time.time()
    return keys


def validate_key(auth_header: str | None) -> dict | None:
    """
    Validate an Authorization header. Returns key metadata or None.
    Accepts: "Bearer sk_swarm_..." or just "sk_swarm_..."
    """
    if not auth_header:
        return None

    token = auth_header.removeprefix("Bearer ").strip()
    if not token.startswith("sk_swarm_"):
        return None

    keys = _load_keys()
    return keys.get(token)
