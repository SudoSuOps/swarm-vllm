"""
Swarm OpenAI-Compatible Inference Gateway

Exposes /v1/chat/completions, /v1/completions, /v1/models
Routes requests to vLLM backends on swarmrails.
Falls back to Together.ai when local GPUs are unreachable.

Usage:
    python -m openai_server.server --port 4000
    # or via start.sh
"""

import argparse
import asyncio
import json
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .auth import validate_key
from .logging import log_request
from .models import FALLBACK_KEY, FALLBACK_MODEL, FALLBACK_URL, MODELS, get_backend, list_models

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _http_client
    _http_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
    yield
    await _http_client.aclose()


app = FastAPI(
    title="Swarm OpenAI Gateway",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _proxy_to_backend(
    backend_url: str,
    backend_model: str,
    payload: dict,
    headers: dict | None = None,
) -> httpx.Response:
    """Forward request to a vLLM backend."""
    payload["model"] = backend_model
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    return await _http_client.post(
        f"{backend_url}/v1/chat/completions",
        json=payload,
        headers=req_headers,
    )


async def _proxy_to_fallback(payload: dict) -> httpx.Response:
    """Forward to Together.ai as fallback."""
    payload["model"] = FALLBACK_MODEL
    return await _http_client.post(
        f"{FALLBACK_URL}/chat/completions",
        json=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {FALLBACK_KEY}",
        },
    )


async def _stream_response(resp: httpx.Response):
    """Yield SSE chunks from upstream without buffering."""
    async for line in resp.aiter_lines():
        yield f"{line}\n"


async def _try_inference(model_id: str, payload: dict) -> tuple[httpx.Response | None, str]:
    """
    Try local vLLM first, fall back to Together.ai.
    Returns (response, backend_name).
    """
    cfg = get_backend(model_id)
    if cfg:
        try:
            resp = await _proxy_to_backend(cfg["backend"], cfg["model"], payload)
            if resp.status_code == 200:
                return resp, cfg["backend"]
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout):
            pass  # fall through to fallback

    # Fallback
    if FALLBACK_KEY:
        try:
            resp = await _proxy_to_fallback(payload)
            if resp.status_code == 200:
                return resp, "together.ai"
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout):
            pass

    return None, ""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/v1/models")
async def v1_models():
    """List available models (OpenAI-compatible)."""
    return {"object": "list", "data": list_models()}


@app.post("/v1/chat/completions")
async def v1_chat_completions(request: Request):
    """OpenAI-compatible chat completions with streaming support."""
    # Auth
    key_meta = validate_key(request.headers.get("authorization"))
    if not key_meta:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    body = await request.json()
    model_id = body.get("model", "")
    messages = body.get("messages", [])
    is_stream = body.get("stream", False)

    # Validate model exists
    if model_id not in [m["id"] for m in list_models()]:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found. Use /v1/models to list available models.")

    t0 = time.time()

    # Streaming path
    if is_stream:
        cfg = get_backend(model_id)
        if not cfg:
            raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")

        try:
            # Use httpx stream for true SSE passthrough
            req = _http_client.build_request(
                "POST",
                f"{cfg['backend']}/v1/chat/completions",
                json={**body, "model": cfg["model"]},
                headers={"Content-Type": "application/json"},
            )
            resp = await _http_client.send(req, stream=True)

            async def _generate():
                collected = []
                async for chunk in resp.aiter_bytes():
                    yield chunk
                    # Try to capture text for logging
                    for line in chunk.decode("utf-8", errors="replace").split("\n"):
                        if line.startswith("data: ") and line != "data: [DONE]":
                            try:
                                d = json.loads(line[6:])
                                delta = d.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if delta:
                                    collected.append(delta)
                            except json.JSONDecodeError:
                                pass
                await resp.aclose()

                # Log after stream completes
                log_request(
                    model=model_id,
                    messages=messages,
                    response_text="".join(collected),
                    latency_ms=(time.time() - t0) * 1000,
                    backend=cfg["backend"],
                    api_key_name=key_meta.get("name", ""),
                    stream=True,
                )

            return StreamingResponse(_generate(), media_type="text/event-stream")

        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout):
            # Fallback for streaming — send non-streamed fallback as SSE
            if FALLBACK_KEY:
                fallback_body = {**body, "stream": False}
                resp, backend = await _try_inference(model_id, fallback_body)
                if resp:
                    data = resp.json()
                    log_request(
                        model=model_id,
                        messages=messages,
                        response_text=data.get("choices", [{}])[0].get("message", {}).get("content", ""),
                        usage=data.get("usage"),
                        latency_ms=(time.time() - t0) * 1000,
                        backend=backend,
                        api_key_name=key_meta.get("name", ""),
                        stream=True,
                    )
                    return JSONResponse(data)
            raise HTTPException(status_code=503, detail="All backends unavailable")

    # Non-streaming path
    resp, backend = await _try_inference(model_id, body)
    if resp is None:
        log_request(
            model=model_id,
            messages=messages,
            latency_ms=(time.time() - t0) * 1000,
            api_key_name=key_meta.get("name", ""),
            status=503,
            error="all backends unavailable",
        )
        raise HTTPException(status_code=503, detail="All backends unavailable")

    data = resp.json()
    response_text = data.get("choices", [{}])[0].get("message", {}).get("content", "")

    log_request(
        model=model_id,
        messages=messages,
        response_text=response_text,
        usage=data.get("usage"),
        latency_ms=(time.time() - t0) * 1000,
        backend=backend,
        api_key_name=key_meta.get("name", ""),
    )

    return JSONResponse(data)


@app.get("/health")
async def health():
    """Health check — pings all vLLM backends."""
    results = {}
    for model_id, cfg in MODELS.items():
        try:
            resp = await _http_client.get(f"{cfg['backend']}/v1/models", timeout=5.0)
            results[model_id] = {"status": "ok", "backend": cfg["backend"]}
        except Exception:
            results[model_id] = {"status": "unreachable", "backend": cfg["backend"]}

    all_ok = all(r["status"] == "ok" for r in results.values())
    return JSONResponse(
        {"status": "healthy" if all_ok else "degraded", "models": results},
        status_code=200 if all_ok else 503,
    )


@app.get("/")
async def root():
    return {
        "name": "Swarm OpenAI Gateway",
        "version": "0.1.0",
        "models": len(list_models()),
        "docs": "/docs",
        "endpoints": ["/v1/models", "/v1/chat/completions", "/health"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Swarm OpenAI Gateway")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=4000, help="Bind port")
    parser.add_argument("--workers", type=int, default=1, help="Uvicorn workers")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(
        "openai_server.server:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
