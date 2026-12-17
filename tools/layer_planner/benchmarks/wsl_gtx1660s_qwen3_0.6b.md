# WSL fast-chain benchmark, 2026-12-16

Machine under WSL:

- GPU: NVIDIA GeForce GTX 1660 SUPER, 6144 MiB (Windows reported ~4338 MiB free)
- driver: 610.88
- model: `Qwen/Qwen3-0.6B`, cached in `/srv/hf`
- image: `bloombee:0.1.0-cu128`
- code: current `main` at the time of the run
- batch: 1, fp16, sampling off, one-node chain, max context 512

The command used the source-tree mount and the current fast path
(`BLOOMBEE_MONOLITHIC=1`, `BLOOMBEE_FAST_ONLY=1`). Bootstrap was local
(`/ip4/127.0.0.1/tcp/31340/...`), the worker had chain listener `0.0.0.0:32801`.

## Results

Measured client-side decode with `scripts/bench_fast_chain.py`, 64 generated
tokens per client (63 counted after the prefill token), two runs:

| worker width | clients | per-client tok/s | aggregate tok/s | TTFT, ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 34.8 | 34.1–34.2 | 55–64 |
| 1 | 2 | 17.5–18.6 | 34.5 | 100–112 |
| 4 | 1 | 15.9 | 15.9 | 55–56 |
| 4 | 4 | 15.3–15.8 | 60.4–60.9 | 54–232 |
| 8 | 8 | 11.6–12.6 | 89.8–92.1 | 85–554 |
| 16 | 16 | 8.2–9.1 | 130.6 | not captured |
| 32 | 32 | 4.1–4.7 | 132.3 | not captured |

The width-8/16/32 runs used `BLOOMBEE_PREFILL_GRAPH=1`,
`BLOOMBEE_PREFILL_CHUNK=32`, `BLOOMBEE_CHAIN_BATCH_WINDOW_MS=1.0`,
`BLOOMBEE_SAMPLING=0`, and the current source mounted over the image.  Width 32
still fit on the card; row mode was 32 rows.  The current code capped executor
replicas at 8 because `BLOOMBEE_MONO_SESSIONS` is capped at 8 by the pool builder.
The lean-channel module `fastchannel.py` is present at HEAD but is not wired into
the decode chain, so there was no flag to enable it.

The aggregate curve saturates between 16 and 32 rows.  On this GTX 1660 SUPER,
width 16 is the sweet spot for maximizing aggregate throughput without paying
the extra per-client latency of width 32; width 8 is a reasonable middle ground.

Worker startup on this machine (process start → `[CHAIN] listening`) took about
21 seconds; most of that is model load plus graph capture. The 4-row worker
reported 1382 MiB allocated / 2006 MiB reserved.

## Baseline without the fast-path flags

Same machine/model, standard RPC path: no `BLOOMBEE_MONOLITHIC`, no chain
listener, no fast-only. Worker `--batch_size 32`, 512 context. Client is
`benchmarks/benchmark_inference.py`, 32 generated tokens, one process.

| client device | batch | effective tok/s |
|---|---:|---:|
| CPU | 1 | 2.78 |
| CPU | 4 | 9.62 |
| CPU | 8 | 15.14 |
| CPU | 16 | 28.77 |
| CPU | 32 | 45.20 |
| GPU | 1 | 9.51 |
| GPU | 4 | 30.84 |
| GPU | 8 | 69.24 |
| GPU | 16 | 95.56 |
| GPU | 32 | 122.98–156.82 (three runs: 125.52, 137.15, 156.82) |

So the maximum end-to-end baseline observed here is **~156.8 tok/s** at batch
32 with the client on the same GPU.  With the default CPU client it is
**45.2 tok/s**.  The old server-side log line for the same kind of run reports
**~209 tok/s**, but that is a stage-local server metric, not client-observed
end-to-end throughput; the client-side number is lower.

The fast path's advantage is per-stream latency: width 1 gives 34.1–34.2 tok/s
with one client, against 2.78 tok/s (CPU client) or 9.51 tok/s (GPU client) on
the standard path with batch 1.  For aggregate throughput at large batch, the
old batch path is at least as good on this old 6 GiB GPU: 156.8 vs 132.3 tok/s.

## Interpretation

- These numbers are one node and a 0.6B model. They are **not** a measurement of
  Gemma-4-31B on fifteen nodes.
- On this old 6 GiB card, width 4 helps aggregate throughput with four
  simultaneous clients, but single-client throughput is lower than width 1.
- The planner’s `~3.72 tok/s` for Gemma / 15 nodes / S=1 is a model estimate
  (sum of assumed per-stage times and hops), not this measurement.
