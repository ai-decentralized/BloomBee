#!/usr/bin/env python3
"""Small client-side benchmark for BloomBee's fast decode chain.

Run inside the BloomBee container, not in the stdlib-only planner environment.
It is intentionally separate from the planner: it measures the current
runtime, it is not used by the placement algorithm.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from transformers import AutoTokenizer

from bloombee.server.decode_chain import ChainSession

PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Numbers are useful because they let us count things.",
    "In the beginning there was a small cluster on a desk.",
    "Explain in one sentence why the sky is blue.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Today the weather is nice and the network is quiet.",
]


async def run_one(host: str, port: int, ids, steps: int, label: str):
    session = ChainSession(host, port)
    await session.connect()
    t0 = time.perf_counter()
    await session.send(ids)
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    tokens = 0
    async for _ in session.generate(steps - 1):
        tokens += 1
    elapsed = time.perf_counter() - t1
    await session.close()
    return {
        "label": label,
        "ttft_ms": ttft_ms,
        "generated_tokens": steps,
        "decode_tokens": tokens,
        "decode_seconds": elapsed,
        "decode_tok_s": tokens / elapsed if elapsed else 0.0,
    }


async def warmup(host: str, port: int, ids, steps: int) -> None:
    await run_one(host, port, ids, steps, "warmup")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=32801)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--clients", type=int, default=1)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=4)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = []
    for idx in range(args.clients):
        prompt = PROMPTS[idx % len(PROMPTS)]
        prompts.append(tokenizer(prompt, return_tensors="pt").input_ids)
    await warmup(args.host, args.port, prompts[0], args.warmup)

    results = []
    for run_idx in range(args.runs):
        t0 = time.perf_counter()
        tasks = [
            run_one(args.host, args.port, prompts[idx], args.steps, f"client{idx + 1}")
            for idx in range(args.clients)
        ]
        client_results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - t0
        total_tokens = sum(item["generated_tokens"] for item in client_results)
        results.append(
            {
                "run": run_idx,
                "clients": args.clients,
                "wall_seconds": elapsed,
                "total_generated_tokens": total_tokens,
                "aggregate_tok_s": total_tokens / elapsed if elapsed else 0.0,
                "client_results": client_results,
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
