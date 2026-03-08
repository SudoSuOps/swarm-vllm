#!/usr/bin/env python3
"""Benchmark vLLM fleet throughput — sequential vs concurrent.

Usage:
    python3 benchmark.py                          # default: localhost:8081/8082
    python3 benchmark.py --host swarmrails        # remote host
    python3 benchmark.py --workers 8              # 8 concurrent workers
    python3 benchmark.py --requests 8 --tokens 1024
"""

import argparse
import concurrent.futures
import json
import sys
import time

import requests


PROMPT = (
    "Analyze a 50,000 sqft warehouse lease at $8.50/sqft NNN in Phoenix, AZ. "
    "Calculate annual base rent, estimate NNN expenses at $3.25/sqft, "
    "determine total occupancy cost, and assess market positioning "
    "relative to Phoenix industrial submarket averages."
)


def bench(url: str, model: str, n_requests: int, n_workers: int, max_tokens: int):
    """Run n_requests through the model with n_workers concurrent."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a CRE analyst."},
            {"role": "user", "content": PROMPT},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }

    results = []

    def send(i):
        t0 = time.time()
        r = requests.post(url, json=payload, timeout=300)
        dt = time.time() - t0
        data = r.json()
        if "error" in data:
            return {"i": i, "time": dt, "tokens": 0, "error": data["error"]}
        tok = data["usage"]["completion_tokens"]
        return {"i": i, "time": dt, "tokens": tok, "tps": tok / dt}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(send, i) for i in range(n_requests)]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
    wall = time.time() - t0

    errors = [r for r in results if "error" in r]
    ok = [r for r in results if "error" not in r]

    total_tok = sum(r["tokens"] for r in ok)
    return {
        "wall": wall,
        "total_tokens": total_tok,
        "aggregate_tps": total_tok / wall if wall > 0 else 0,
        "avg_tps": sum(r["tps"] for r in ok) / len(ok) if ok else 0,
        "errors": len(errors),
        "ok": len(ok),
    }


def discover_models(host: str):
    """Find running vLLM servers on standard ports."""
    models = []
    for port, label in [(8081, "9B"), (8082, "27B")]:
        url = f"http://{host}:{port}"
        try:
            r = requests.get(f"{url}/v1/models", timeout=5)
            data = r.json()
            model_id = data["data"][0]["id"]
            models.append({
                "url": f"{url}/v1/chat/completions",
                "model": model_id,
                "label": f"{model_id} ({label})",
                "port": port,
            })
        except Exception:
            pass
    return models


def main():
    parser = argparse.ArgumentParser(description="Benchmark vLLM fleet")
    parser.add_argument("--host", default="localhost", help="vLLM host")
    parser.add_argument("--requests", type=int, default=4, help="Requests per test")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers")
    parser.add_argument("--tokens", type=int, default=512, help="Max tokens per request")
    args = parser.parse_args()

    models = discover_models(args.host)
    if not models:
        print(f"No vLLM servers found on {args.host}:8081/8082")
        sys.exit(1)

    print("=" * 64)
    print(f"  vLLM THROUGHPUT BENCHMARK")
    print(f"  Host: {args.host} | Requests: {args.requests} | Max tokens: {args.tokens}")
    print("=" * 64)
    print()

    all_results = []

    for m in models:
        for n_workers in [1, args.workers]:
            mode = "Sequential" if n_workers == 1 else f"Concurrent x{n_workers}"
            r = bench(m["url"], m["model"], args.requests, n_workers, args.tokens)
            all_results.append((m["label"], mode, r))

            status = f"{r['ok']}/{args.requests} ok"
            if r["errors"]:
                status += f", {r['errors']} errors"

            print(
                f"  {m['label']:30s} | {mode:14s} | "
                f"{r['wall']:5.1f}s | {r['total_tokens']:5d} tok | "
                f"{r['aggregate_tps']:6.1f} tok/s | {status}"
            )
        print()

    # Summary
    seq_total = sum(r["aggregate_tps"] for _, mode, r in all_results if mode == "Sequential")
    conc_total = sum(r["aggregate_tps"] for _, mode, r in all_results if mode != "Sequential")

    if seq_total > 0 and conc_total > 0:
        print(f"  Combined sequential:  {seq_total:6.1f} tok/s")
        print(f"  Combined concurrent:  {conc_total:6.1f} tok/s")
        print(f"  Speedup:              {conc_total/seq_total:5.1f}x")
    print()
    print("=" * 64)


if __name__ == "__main__":
    main()
