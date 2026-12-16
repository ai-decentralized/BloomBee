"""N concurrent decode-chain sessions: throughput per client and in total.

The decode chain keeps the token loop inside the worker: a session sends one
prompt frame over TCP and then only collects tokens. This script opens
``--clients`` sessions at once, prints each one's tokens/s and time to first
token, and the aggregate rate.

    python benchmarks/chain_bench.py --port 32801 --clients 8 --steps 64

Greedy by default. ``--temperature > 0`` samples inside the worker's captured
graph (the worker must run with BLOOMBEE_SAMPLING=1). By default every prompt
is also decoded alone first, so the batched tokens can be compared with the
solo run (``match_solo``); pass ``--no-check`` to skip that pass.
"""
import argparse
import asyncio
import time

from transformers import AutoTokenizer

from bloombee.server.decode_chain import ChainSession

PROMPTS = [
    "The quick brown fox",
    "Numbers are useful because they let us count things",
    "In the beginning",
    "Today the weather is",
    "Explain in one sentence why the sky is blue and sunsets are red",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "\u0421\u043f\u0438\u0441\u043e\u043a \u043f\u043e\u043a\u0443\u043f\u043e\u043a \u043d\u0430 \u043d\u0435\u0434\u0435\u043b\u044e: \u043c\u043e\u043b\u043e\u043a\u043e, \u0445\u043b\u0435\u0431, ",
    "A good cup of coffee needs fresh beans, the right grind and",
]


async def one(host, port, ids, steps, temperature, top_p, seed):
    sess = ChainSession(host, port)
    await sess.connect()
    if temperature > 0:
        await sess.set_sampling(temperature, top_p, seed)
    t0 = time.perf_counter()
    out = await sess.send(ids)  # prefill; the response is the first token
    ttft = (time.perf_counter() - t0) * 1000
    toks = [int(out.reshape(-1)[-1])]
    t1 = time.perf_counter()
    async for tid in sess.generate(steps - 1):  # decode, one token per replay
        toks.append(int(tid))
    ms = (time.perf_counter() - t1) * 1000 / max(1, len(toks) - 1)
    await sess.close()
    return ttft, ms, toks


async def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True, help="chain port of the worker")
    ap.add_argument("--clients", type=int, default=8, help="concurrent sessions")
    ap.add_argument("--steps", type=int, default=64, help="tokens generated per session")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="tokenizer only")
    ap.add_argument(
        "--temperature", type=float, default=0.0, help="0 = greedy; needs BLOOMBEE_SAMPLING=1 on the worker"
    )
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--check",
        dest="check",
        action="store_true",
        default=True,
        help="decode every prompt solo first and print match_solo (default)",
    )
    ap.add_argument("--no-check", dest="check", action="store_false")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    ids = [tok(PROMPTS[i % len(PROMPTS)], return_tensors="pt").input_ids for i in range(a.clients)]

    refs = []
    solo_ms = []
    if a.check:
        for p in ids:
            _, ms, toks = await one(a.host, a.port, p, a.steps, a.temperature, a.top_p, a.seed)
            refs.append(toks)
            solo_ms.append(round(ms, 2))
        print("solo_ms:", solo_ms)

    wall0 = time.perf_counter()
    res = await asyncio.gather(
        *(one(a.host, a.port, ids[i], a.steps, a.temperature, a.top_p, a.seed) for i in range(a.clients))
    )
    wall = time.perf_counter() - wall0

    print(
        f"N={a.clients} per-client tok/s={[round(1000 / r[1], 1) for r in res]} "
        f"ms/token={[round(r[1], 2) for r in res]} "
        f"ttft_ms={[round(r[0]) for r in res]} "
        f"total={sum(len(r[2]) for r in res) / wall:.1f} tok/s wall={wall:.2f}s"
    )
    if a.check:
        print("match_solo:", [res[i][2] == refs[i] for i in range(a.clients)])


asyncio.run(main())
