# Fast LoRA fine-tuning on BloomBee

`DistributedLoRA` keeps the adapters and the optimizer on the client and runs the frozen
backbone on workers (the default). `WorkerLoRATrainer` moves adapters and optimizer onto the
workers and merges several chains DiLoCo-style (see "Worker-side training" below). This page
lists what makes training fast, what is exact, what is opt-in and lossy, and the measurements.
Reproduce with `benchmarks/benchmark_lora.py`.

## What it does

| Change | Effect | Exact? |
|---|---|---|
| Workers keep each layer's input and autograd graph between forward and backward (`rpc_lora_stream` protocol v2; budgeted, TTL, stateless fallback on any miss) | backward no longer re-uploads inputs/adapters or recomputes the span: ~5L to ~3L layer-passes | yes |
| One Runtime task per span instead of per layer | removes per-layer queue round trips | yes |
| Training-only block for LLaMA/Qwen3: fused SDPA attention, no KV writes, no Task rebuilds, q/k/v and gate/up adapters in one GEMM | faster, much less activation memory | same math as HF SDPA (fp16 rounding differs from eager) |
| Adapters cached on the worker per (client, span, version) | A/B upload only after an optimizer step changed them | yes |
| `DistributedLoRA.train_step(batch, micro_batches=M)` | microbatches pipeline across spans (span k does m while span k+1 does m-1) and spread over replicas; workers sum adapter gradients and the client fetches them once | gradients equal whole-batch gradients (fp32 addition order) |
| `adapter_wire="bfloat16"` (opt-in) | adapters up and gradients down as bf16; fp32 masters/optimizer/sums | lossy, gate-checked |
| `boundary_compression="int8" / "hadamard-int8"` (opt-in) | activations and their gradients as int8 with a bf16 scale per 32 channels | lossy, gate-checked |
| `train_step(grad_scale=1024)` (opt-in) | fp16 activation gradients no longer underflow: accuracy of full-precision training | more accurate than fp16 training |
| `LoRAConfig(freeze_a=True)` (opt-in) | only B is trained and sent: half the adapter traffic, exact merging across chains | different model class; see its cost below |

Everything lossy is off by default.

## Measurements

Hardware: 2x RTX A6000 (context3), one worker per GPU, client on GPU 0, fp16 base, LoRA
r=16 on all 7 projections, batch 4 x 512 tokens, AdamW. "Eval gap" is the relative
difference of held-out loss between the BloomBee run and HF+PEFT training the same adapter
on the same batches on one GPU (gate: 0.5%).

LAN (local GPUs):

| Model | Run | s/step | tokens/s | speedup | eval gap |
|---|---|---|---|---|---|
| TinyLlama-1.1B | upstream baseline | 2.85 | 719 | 1.00x | 9.2e-4 |
| | cached protocol + fast path | 1.17 | 1745 | 2.43x | 2e-5 |
| | + 4 microbatches | 0.98 | 2095 | 2.91x | 4e-5 |
| | + bf16 adapters | 0.97 | | 2.9x | 3e-5 |
| | + int8 / hadamard-int8 activations | 1.00 / 1.02 | | 2.9x | 2.6e-4 / 2e-5 |
| Qwen3-8B | upstream baseline | 7.23 | 283 | 1.00x | n/a |
| | cached protocol + fast path | 3.20 | 639 | 2.26x | n/a |
| | + 4 microbatches | 2.25 | 910 | 3.21x | 1.9e-4 |

Simulated internet (client link 50 ms latency, 200 Mbit/s, shared by all messages), TinyLlama:

| Run | s/step | speedup | bytes sent / step | eval gap |
|---|---|---|---|---|
| upstream baseline | 12.96 | 1.00x | 151 MB | n/a |
| cached protocol + fast path | 8.53 | 1.52x | 84 MB | n/a |
| + 4 microbatches | 6.77 | 1.91x | 84 MB | n/a |
| + bf16 adapters | 4.75 | 2.73x | 59 MB | 1e-5 |
| + bf16 adapters + hadamard-int8 | 4.20 | 3.09x | 43 MB | 2.3e-4 |

LAN gains come from compute (cached state, SDPA) and pipelining; on slow links the adapter
traffic (about 70 MB each way per step here) dominates, which is what `adapter_wire`
addresses. A worker-side optimizer would remove it entirely but gives up the
client-owned-optimizer design (fault tolerance, checkpointing); not attempted.

## Data parallelism over replicas

When several workers serve the same span, `train_step` spreads microbatches over them. Adapters
and the optimizer stay on the client, so there is no all-reduce: gradients just add up. A
microbatch picks its replicas when it starts (least busy, so faster replicas take more work), and
with replicated spans the number in flight is capped at twice the number of workers.

`DistributedLoRA(..., replica_sync="peer")` (default) keeps the client's traffic independent of
the replica count: the client uploads each adapter version to one replica per span, the others
pull it from there (worker to worker; the unguessable adapter version authorises the pull), and
one leader replica sums the replicas' gradient sums before the client downloads them. A failed
pull falls back to a direct upload. `replica_sync="client"` exchanges adapters and gradients
with every replica (cheaper for 2 replicas on a fast client link).

Worker cache fix found while measuring: kept autograd graphs could fill the whole activation
budget, so later microbatches could not even store their inputs and the client redid the span
statelessly (re-sending activations and a full adapter upload). Old graphs are now dropped
(recomputed in backward) before any "budget" miss is reported. TinyLlama, batch 32 on one
GPU: 6.70 -> 3.81 s/step, 835 MB -> 185 MB sent per step.

Replica scaling, TinyLlama, batch 32 (16 microbatches), s/step. Replica counts above one are
emulated on one GPU with `BLOOMBEE_SIM_COMPUTE` (workers skip the math and sleep the time
measured on a dedicated A6000: 2.19 us forward, 5.0 us backward per layer-token, 13 ms per task;
emulated 1 replica 3.90 s vs real 3.81 s). Emulation checks timing and the protocol, not
accuracy; accuracy of the replicated path is covered by `tests/run_lora_replicas.py`.

| Replicas | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| light adapters (q, v; r=8), peer sync | 3.38 | 2.01 | 1.46 | 1.62 |
| heavy adapters (7 projections; r=16, 50 MB), peer sync | 3.93 | 2.86 | 2.95 | 4.29 |
| heavy adapters, client sync | 3.93 | 2.49 | 7.04 | n/a |

Simulated 50 ms / 200 Mbit/s client link, heavy adapters: 1 replica 11.0 s, 2: 11.7 s (client
sync 15.1 s), 4: 11.6 s (client sync 27.7 s). Client bytes per step with 4 replicas: 185 MB
(peer sync, same as one replica) vs 337 MB (client sync).

What limits it: every activation still crosses the client link, so the speedup saturates near
2.3x at 4 replicas and replicas cannot help when that link is the bottleneck (use
`boundary_compression` / `adapter_wire` there). Heavy adapters add a fixed per-step sync (upload,
pull, reduce, download) that data parallelism cannot shrink; the leader sums its peers' gradients one
at a time (fetching them all concurrently was 3x slower with 7 peers: the leader's handler process,
not the link, is the limit), so 8 replicas with heavy adapters get slower than 4. A tree reduce
is the next step; with light adapters 8 replicas are still within 11% of 4.

## Worker-side training and Decoupled DiLoCo

`WorkerLoRATrainer` (`bloombee/client/lora_worker_train.py`) moves training into the swarm; the
client-side `DistributedLoRA` path above is unchanged and stays the default.

- **Chain.** One worker per span, covering every layer. Each worker owns its layers' trainable
  adapters (fp32), their AdamW state and gradient sums.
- **One step.** The client sends token ids and labels to the first worker, once. It embeds them,
  pipelines the microbatches down the chain (each worker calls the next and waits for the output
  gradient), the last worker computes norm, lm_head and the loss, and the step is applied down the
  chain with one global gradient-clipping coefficient. The client receives the loss.
- **Several chains** train on their own batches and are merged Decoupled-DiLoCo-style
  ([arXiv 2604.21428](https://arxiv.org/abs/2604.21428)). The client is the syncer: it holds the
  global adapters and an outer SGD optimizer. Each fragment (a span, or part of it) is merged every
  `sync_period` steps at its own offset, once `quorum` chains have got that far plus a short grace
  window, weighting each chain by tokens x (tokens / steps). Chains never wait
  (`sync_mode="blocking"` makes them). With `shared=True` they draw batches from one pool, so faster
  chains do more of the work.
- **Failures.** A dead stage is replaced by any worker that serves its layers, copying adapters and
  optimizer state from the same stage of another chain (else the global adapters), and the failed
  step is redone. A step is applied exactly once.
- **Frozen A** (`LoRAConfig(freeze_a=True)`): A is generated from a seed everywhere and only B is
  trained and sent. Averaging B across chains is then exact for B x A. With full LoRA, merging
  chains that trained separately is approximate.

```python
model = DistributedLoRA(base, LoRAConfig(r=16, lora_alpha=32, freeze_a=True))
trainer = WorkerLoRATrainer(model, chains=2, micro_batches=4, sync_period=8)
trainer.fit(lambda chain, step: batches[chain][step], steps=100)
trainer.pull_global()
model.save_pretrained("adapter")
trainer.close()
```

Exactness (checked by `tests/run_lora_worker_train.py`): one chain gives the gradients and updates
of whole-batch training (PEFT parity); chains merged every step with inner SGD equal one chain on
the joint batch. With inner AdamW or `sync_period > 1` merged chains are a different (local-SGD)
algorithm, so compare held-out loss.

Limits: workers see token ids and labels (they already see activations, which can be inverted);
the training state cannot be evicted, so a worker admits a job only if it fits
`BLOOMBEE_LORA_TRAIN_BYTES`; the global adapters live on the client.

### Worker-side results

Cluster nodes with V100-SXM2 32 GB GPUs (Xeon 4216 hosts, much slower than the A6000 machine
above, so compare only within a table). TinyLlama-1.1B, databricks-dolly-15k, batch 4 x 512,
r=16 on 7 projections, AdamW lr 2e-4 unless stated, grad clip 1.0. Every run is scored on the
same 32 held-out batches. One run per configuration. "t<=1.82" is the training time until the
held-out loss first reaches 1.82 (sampled every 24 steps). Internet links are emulated
(`benchmarks/topologies/`).

**Client-side path vs one worker-side chain** (2 GPUs, 2 stages, 4 microbatches; 120 steps on
LAN, 24 on the internet topologies):

| Network | Run | s/step | speedup | client MB/step | held-out loss | gap to PEFT |
|---|---|---|---|---|---|---|
| LAN | client path | 2.46 | 1.00x | 168 | 1.8018 | 0.04% |
| LAN | client path, frozen A | 1.90 | 1.29x | 118 | 1.8166 | 0.02% |
| LAN | worker side | 1.28 | 1.93x | 3.0 | 1.7974 | 0.21% |
| LAN | worker side, frozen A | 1.18 | 2.09x | 1.5 | 1.8154 | 0.05% |
| wan | client path | 9.20 | 1.00x | 168 | 1.8317 | |
| wan | client path, bf16 + hadamard-int8 | 5.52 | 1.67x | 86 | 1.8318 | |
| wan | worker side | 1.34 | 6.9x | 2.1 | 1.8311 | |
| wan | worker side, frozen A, hadamard-int8 | 1.28 | 7.2x | 1.1 | 1.8562 | |
| edge | client path, bf16 + hadamard-int8 | 6.21 | 1.00x | 86 | 1.8319 | |
| edge | worker side, frozen A, hadamard-int8 | 1.52 | 4.1x | 1.1 | 1.8562 | |

The 0.21% "gap" is fp16 underflow in the PEFT reference, not in the worker path: see the loss
scaling table below. Frozen-A rows have a higher loss because freezing A costs accuracy at the
same learning rate.

**Microbatches.** On this hardware the per-task overhead outweighs pipelining in worker mode:
LAN s/step with 1 / 2 / 4 microbatches is 0.88 / 0.93 / 1.24 (frozen A), and on `wan` 0.96 /
1.02 / 1.21. The client path prefers 4 (2.29 / 2.04 / 1.93). At batch 16: worker side 1.82
s/step (4346 tokens/s), client path 3.44 (2381).

**Several chains (DiLoCo)**, 4 GPUs, LAN, every run trains the same 240 batches, frozen A:

| Run | wall s | speedup | held-out loss | t<=1.82 s |
|---|---|---|---|---|
| client path, 2 stages x 2 replicas | 524 | 1.00x | 1.8016 | 261 |
| client path, same, lr 4e-4 | 554 | 0.95x | 1.7951 | 218 |
| client path, same, lr 8e-4 | 571 | 0.92x | 1.8033 | 285 |
| worker side, 1 chain of 4 stages | 297 | 1.77x | 1.7993 | 146 |
| 2 chains, H=1, blocking | 198 | 2.6x | 1.8111 | 155 |
| 2 chains, H=8, blocking | 132 | 4.0x | 1.8111 | 102 |
| 2 chains, H=8, decoupled | 120 | 4.4x | 1.8140 | 106 |
| 2 chains, H=32, decoupled | 122 | 4.3x | 1.8120 | 107 |
| 2 chains, H=8, outer lr 2 | 123 | 4.2x | 1.8042 | 85 |
| 2 chains, H=8, worker lr 4e-4 | 122 | 4.3x | 1.8016 | 71 |
| **2 chains, H=8, worker lr 8e-4** | 121 | 4.3x | **1.7933** | **58** |
| 4 chains, H=8 | 68 | 7.7x | 1.8344 | not reached |
| 4 chains, H=4 / H=16 | 70 / 67 | | 1.8494 / 1.8293 | not reached |
| 4 chains, H=8, quorum 4 | 69 | 7.6x | 1.8328 | not reached |
| 4 chains, H=8, outer momentum 0.9 (lr 0.5) | 69 | 7.6x | 1.8323 | not reached |
| 4 chains, H=8, RDA merge | 71 | 7.4x | 1.8254 | not reached |
| 4 chains, H=8, keep local progress | 67 | 7.8x | 1.8260 | not reached |
| 4 chains, H=8, outer lr 2 | 69 | 7.6x | 1.8233 | not reached |
| 4 chains, H=8, worker lr 8e-4 | 67 | 7.9x | 1.8068 | 44 |
| 4 chains, H=8, worker lr 8e-4, keep local | 69 | 7.6x | 1.8006 | 45 |
| **4 chains, H=8, worker lr 1.6e-3** | 69 | 7.6x | **1.7972** | **38** |
| 4 chains, H=8, full LoRA (A and B averaged) | 75 | 7.0x | 1.8113 | not reached |

**Raise the worker learning rate with the number of chains.** Merging averages M chains that
each saw 1/M of the data; at the single-chain rate the model trains too little. Scaling the
inner rate about linearly with M recovered the loss. It also helps the single-trainer baseline a
little, so compare with the lr 4e-4 client row too.

**Mixed GPUs over the internet** (2 chains; one chain on GPUs 2.5x slower; `wan`; 80 batches):

| Run | wall s | held-out loss | t<=1.84 s |
|---|---|---|---|
| client path, 2 stages x 2 replicas | 574 | 1.8253 | 344 |
| client path, same, lr 4e-4 | 585 | 1.8206 | 235 |
| blocking H=8 | 142 | 1.8380 | 142 |
| decoupled H=8 | 115 | 1.8365 | 115 |
| decoupled, shared batch pool | 74 | 1.8428 | not reached |
| decoupled, pool, quorum 2 | 68 | 1.8380 | 68 |
| decoupled, pool, keep local | 72 | 1.8344 | 64 |
| decoupled, lr 4e-4 | 112 | 1.8260 | 52 |
| **decoupled, pool, keep local, lr 4e-4** | 73 | **1.8232** | **37** |

With the shared pool the fast chain trained 54 batches and the slow one 26. Removing the grace
window changed little (1.8414); int8 activations between workers halved worker-to-worker bytes
(1.8423).

**Failures** (2 chains x 2 stages, decoupled H=8, 200 batches; a killed worker restarts after
about 20 s; there is no spare, so recovery waits for the restart):

| Run | wall s | held-out loss | recovery s |
|---|---|---|---|
| no failure | 99 | 1.8188 | |
| one worker killed | 158 | 1.8140 | 48 |
| one killed, shared pool | 130 | 1.8153 | 48 |
| random failure, shared pool | 116 | 1.8167 | 33 |
| no failure, lr 4e-4 | 99 | 1.8056 | |
| one worker killed, lr 4e-4 | 152 | 1.8016 | 48 |

With a spare worker the replacement takes under a second (`tests/run_lora_worker_train.py`).

### What freezing A costs

Single GPU, HF + PEFT, 240 steps, mean held-out loss over 3 seeds
(`benchmarks/frozen_a_study.py`):

| Adapter | lr | held-out loss | vs full LoRA |
|---|---|---|---|
| full LoRA r=16 | 2e-4 | 1.7805 | |
| frozen A r=16 | 2e-4 | 1.7968 | +0.92% |
| frozen A r=16 | 5e-4 | 1.7875 | +0.39% |
| frozen A r=32 (same trainable count as full r=16) | 2e-4 | 1.7856 | +0.29% |

With frozen A, use a higher learning rate or double the rank.

### Loss scaling (fp16 activation gradients)

TinyLlama, 60 steps; relative held-out loss gap to a **float32** PEFT reference:

| Path | without scaling | grad_scale 1024 |
|---|---|---|
| client path (`train_step(grad_scale=...)`, off by default) | 0.13% | 0.001% |
| worker side (on by default) | 0.13% | 0.002% |

On Qwen3-8B (36 layers) the effect is large for full LoRA (20 steps, 8 held-out batches). A
float32 reference does not fit a 32 GB GPU, so the check is that the two independent scaled
paths agree with each other and the unscaled ones agree with fp16 PEFT:

| Qwen3-8B held-out loss | full LoRA | frozen A |
|---|---|---|
| HF + PEFT, fp16 | 1.9949 | 1.9958 |
| client path, no scaling | 1.9972 | 1.9967 |
| worker side, grad_scale 1 | 1.9965 | 1.9969 |
| client path, grad_scale 1024 | **1.9210** | 1.9917 |
| worker side, grad_scale 1024 | **1.9211** | 1.9918 |

Unscaled, full LoRA trains no better than frozen A here, which suggests most of the A gradients
underflow to zero in fp16. Turn scaling on (`grad_scale=1024`) for client-side training of deep
models; a non-finite step raises (client path) or is skipped and the scale halved (worker side).

### Qwen3-8B throughput

2 GPUs, 2 stages, 4 microbatches (20 steps LAN, 10 `wan`):

| Network | Run | s/step | speedup | client MB/step |
|---|---|---|---|---|
| LAN | client path | 5.61 | 1.00x | 484 |
| LAN | worker side | 2.11 | 2.7x | 8.8 |
| LAN | client path, frozen A | 3.87 | 1.00x | 314 |
| LAN | worker side, frozen A | 1.90 | 2.0x | 4.5 |
| wan | client path | 25.17 | 1.00x | 484 |
| wan | client path, bf16 + hadamard-int8 | 14.30 | 1.8x | 246 |
| wan | worker side | 2.21 | 11.4x | 18 |
| wan | worker side, frozen A, hadamard-int8 | 1.91 | 13.2x | 9 |

## Usage

```bash
# every worker
BLOOMBEE_ENABLE_LORA=1 python -m bloombee.cli.run_server <model> ...

# client
python examples/train_lora.py --model <model> --initial_peers ... --data train.jsonl \
    --output out --micro_batches 4                    # exact
#   add --adapter_wire bfloat16 --boundary_compression hadamard-int8 on slow links
```

```bash
# adapters and optimizer on the workers: 2 chains, merged every 8 steps
python examples/train_lora.py --model <model> --initial_peers ... --data train.jsonl \
    --output out --micro_batches 1 --worker_chains 2 --sync_period 8 --freeze_a --lr 8e-4
```

```python
model = DistributedLoRA(base, LoRAConfig(...), adapter_wire="bfloat16")  # options are keyword-only
loss = model.train_step(ids, labels=ids, micro_batches=4)                  # backward included
optimizer.step()
```

Benchmark and accuracy gate:

```bash
python benchmarks/benchmark_lora.py --model Qwen/Qwen3-8B --gpus 0,1 --batch 4 --seq 512 \
    --use-train-step --micro-batches 4 --reference --sim-link 50,200 --output out/run
```

Worker switches are in `README.environment-switches.md`.

## Notes

- Not yet handled: BloomBee's model classes fail with Transformers 5.24 (`forward() got an
  unexpected keyword argument 'cache'`); these runs used 5.20.1.
- On a shared cluster node running several jobs, workers sometimes aborted with "could not
  unlink the shared memory file" and the client received cut-off replies (cause not confirmed).
  The client now detects those and retries when safe; a lost reply to a backward whose gradients
  a worker may already have summed fails the step. Benchmarks rerun with
  `HIVEMIND_MEMORY_SHARING_STRATEGY=file_descriptor` completed.
- Cached backward state is per forward. If a worker restarts or the route changes between
  forward and backward, the client transparently re-sends (stateless path, same gradients).
- With `accumulate_on_workers` (default in `train_step`) a worker that loses its gradient
  sums before `collect` makes the step fail loudly ("redo the step") instead of silently
  dropping gradients.
- Models: LLaMA and Qwen3 dense blocks (as before). Tensor-parallel blocks are unsupported.
