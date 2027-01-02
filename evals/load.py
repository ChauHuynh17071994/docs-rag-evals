"""Load test: concurrent /ask requests against the app, in process.

Requests go through the full ASGI stack (middleware, validation, auth, rate limit,
cache) via ``httpx.ASGITransport``, so no server or network is involved and the numbers
measure the application, not a socket. With the offline backend this is the cost of
retrieval and the web layer; with ``RAG_BACKEND=claude`` it includes the model call.

Usage::

    python -m evals.load                          # 200 requests, concurrency 8
    python -m evals.load --requests 500 --concurrency 16 --cache 256
    python -m evals.load --out load.md --json load.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

from .run_eval import load_dataset


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, min(len(ordered), math.ceil(q / 100 * len(ordered))))
    return ordered[rank - 1]


async def run(app, questions: list[str], requests: int, concurrency: int) -> dict:
    latencies: list[float] = []
    statuses: dict[int, int] = {}
    cached = 0
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(requests):
        queue.put_nowait(questions[i % len(questions)])

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://load") as client:

        async def worker() -> None:
            nonlocal cached
            while True:
                try:
                    question = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                start = time.perf_counter()
                response = await client.post("/ask", json={"question": question})
                latencies.append((time.perf_counter() - start) * 1000)
                statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
                if response.status_code == 200 and response.json().get("cached"):
                    cached += 1

        wall = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - wall

    return {
        "requests": requests,
        "concurrency": concurrency,
        "ok": statuses.get(200, 0),
        "statuses": {str(k): v for k, v in sorted(statuses.items())},
        "cached": cached,
        "wall_s": round(wall, 3),
        "throughput_rps": round(requests / wall, 1),
        "p50_ms": round(percentile(latencies, 50), 2),
        "p95_ms": round(percentile(latencies, 95), 2),
        "p99_ms": round(percentile(latencies, 99), 2),
        "mean_ms": round(statistics.fmean(latencies), 2),
        "max_ms": round(max(latencies), 2),
    }


def to_markdown(result: dict, backend: str) -> str:
    cols = ["requests", "concurrency", "ok", "cached", "throughput_rps"]
    cols += ["p50_ms", "p95_ms", "p99_ms", "max_ms"]
    lines = [
        f"Backend `{backend}`, in-process ASGI, {result['wall_s']} s wall time.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
        "| " + " | ".join(str(result[c]) for c in cols) + " |",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--cache", type=int, default=0, help="answer cache size (RAG_CACHE_SIZE)")
    parser.add_argument("--dataset", default="evals/dataset.jsonl")
    parser.add_argument("--out", help="write the Markdown table to this file")
    parser.add_argument("--json", dest="json_out", help="write the result as JSON to this file")
    args = parser.parse_args(argv)
    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be at least 1")

    os.environ["RAG_CACHE_SIZE"] = str(args.cache)
    os.environ.setdefault("RAG_LOG_LEVEL", "WARNING")
    from rag import api

    api.get_cache.cache_clear()
    questions = [row["question"] for row in load_dataset(args.dataset)]
    result = asyncio.run(run(api.app, questions, args.requests, args.concurrency))
    markdown = to_markdown(result, api.get_pipeline().llm.name)
    print(markdown, end="")
    if args.out:
        Path(args.out).write_text(markdown, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["ok"] == result["requests"] else 1


if __name__ == "__main__":
    sys.exit(main())
