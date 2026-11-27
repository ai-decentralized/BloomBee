"""Standard LoRA on BloomBee workers; client AdamW and explicit accumulation.

With --worker_chains N the adapters and AdamW live on the workers instead: N chains of workers
train on their own batches (activations go worker to worker, the last worker computes the loss)
and merge every --sync_period steps, Decoupled-DiLoCo style. --freeze_a is recommended then:
merging chains is exact in B x A only with a shared A.

Input: local JSONL records {"text": "..."}. Concatenate with EOS, chunk into
unpadded fixed-length causal sequences. All workers need BLOOMBEE_ENABLE_LORA=1.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from bloombee import AutoDistributedModelForCausalLM, DistributedLoRA, LoRAConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--initial_peers", nargs="+", required=True)
    parser.add_argument("--dht_prefix")
    parser.add_argument("--data", type=Path, required=True, help='Local JSONL: {"text": "..."}')
    parser.add_argument("--output", type=Path, required=True)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume_adapter", type=Path, help="Weights only; starts a fresh optimizer")
    resume.add_argument("--resume_checkpoint", type=Path, help="Restore adapter, optimizer, step and RNG")
    parser.add_argument("--checkpoint_every", type=int, default=0, help="Optimizer steps; 0 saves only at the end")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--freeze_a", action="store_true", help="train only B; A is generated from --a_seed")
    parser.add_argument("--a_seed", type=int, default=0)
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--micro_batches",
        type=int,
        default=1,
        help="Split each batch into this many microbatches that pipeline across workers (same gradients)",
    )
    parser.add_argument(
        "--adapter_wire",
        default="float32",
        choices=("float32", "bfloat16"),
        help="Opt-in: send adapters/gradients as bf16 (half the adapter traffic); masters stay fp32",
    )
    parser.add_argument(
        "--boundary_compression",
        default="none",
        choices=("none", "int8", "hadamard-int8"),
        help="Opt-in lossy compression of activations/gradients on the network; default is exact",
    )
    parser.add_argument(
        "--replica_sync",
        default="peer",
        choices=("peer", "client"),
        help="Replicated spans: peer (replicas pull adapters from one seed, a leader sums gradients) or client",
    )
    parser.add_argument(
        "--grad_scale", type=float, default=1024.0,
        help="Loss scale against fp16 gradient underflow (client path: used by train_step, 1 disables)",
    )  # fmt: skip
    parser.add_argument("--worker_chains", type=int, default=0, help="train on the workers with this many chains")
    parser.add_argument("--sync_period", type=int, default=8, help="worker chains: steps between merges (H)")
    parser.add_argument("--sync_mode", default="decoupled", choices=("blocking", "decoupled"))
    parser.add_argument("--quorum", type=int, default=1, help="worker chains: chains needed before a merge")
    args = parser.parse_args()
    if args.worker_chains and (args.resume_checkpoint or args.gradient_accumulation_steps != 1):
        raise ValueError("Worker-side training resumes from --resume_adapter only and uses --micro_batches")
    if min(args.steps, args.batch_size, args.gradient_accumulation_steps) < 1 or args.seq_len < 2:
        raise ValueError("steps, batch and accumulation must be positive; seq_len must be >=2")
    if args.checkpoint_every < 0:
        raise ValueError("checkpoint_every must be nonnegative")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokens = []
    for line in args.data.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        tokens.extend(tokenizer(record["text"], add_special_tokens=True)["input_ids"])
        if tokenizer.eos_token_id is not None:
            tokens.append(tokenizer.eos_token_id)
    count = len(tokens) // args.seq_len
    if count < 1:
        raise ValueError("Dataset is shorter than one unpadded seq_len chunk")
    chunks = torch.tensor(tokens[: count * args.seq_len]).view(count, args.seq_len)
    training_config = dict(
        model=args.model,
        device=args.device,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        accumulation=args.gradient_accumulation_steps,
        lr=args.lr,
        tokens_sha256=hashlib.sha256(chunks.numpy().tobytes()).hexdigest(),
    )
    losses, start_step = [], 0
    if args.resume_checkpoint:
        saved = torch.load(args.resume_checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
        if saved["metadata"]["training_config"] != training_config:
            raise ValueError("Resume requires the same model, tokenized data, device and training settings")
        start_step, losses = saved["step"], saved["metadata"]["losses"]
        if args.steps < start_step:
            raise ValueError("steps is the total target step count and cannot precede the checkpoint")
        del saved
    if (args.output / f"checkpoint-{args.steps}").exists():
        raise FileExistsError("Use a fresh output directory; final checkpoint already exists")
    kwargs = dict(
        initial_peers=args.initial_peers,
        torch_dtype=torch.float16,
        request_timeout=300,
        connect_timeout=30,
        max_retries=1,
    )
    if args.dht_prefix:
        kwargs["dht_prefix"] = args.dht_prefix
    base = AutoDistributedModelForCausalLM.from_pretrained(args.model, **kwargs).to(args.device)
    if args.resume_adapter or args.resume_checkpoint:
        model = DistributedLoRA.from_pretrained(
            base, args.resume_adapter or args.resume_checkpoint,
            boundary_compression=args.boundary_compression,
            adapter_wire=args.adapter_wire,
            replica_sync=args.replica_sync,
        )
    else:
        model = DistributedLoRA(
            base,
            LoRAConfig(
                args.r, args.lora_alpha, args.lora_dropout, tuple(args.target_modules),
                freeze_a=args.freeze_a, a_seed=args.a_seed,
            ),
            boundary_compression=args.boundary_compression,
            adapter_wire=args.adapter_wire,
            replica_sync=args.replica_sync,
        )
    model.to(args.device).train()
    if args.worker_chains:
        try:
            train_on_workers(model, chunks, args)
        finally:
            model.remote_layers.sequence_manager.shutdown()
        return
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    start = time.perf_counter()
    try:
        if args.resume_checkpoint:
            model.load_training_state(args.resume_checkpoint, optimizer)
        for step in range(start_step, args.steps):
            optimizer.zero_grad(set_to_none=True)
            mean_loss = 0.0
            for _ in range(args.gradient_accumulation_steps):
                ids = chunks[torch.randint(count, (args.batch_size,), device="cpu")].to(args.device)
                if args.micro_batches > 1 or args.grad_scale != 1:
                    loss = model.train_step(
                        ids,
                        labels=ids,
                        micro_batches=min(args.micro_batches, len(ids)),
                        grad_scale=args.grad_scale,
                        loss_scale=1.0 / args.gradient_accumulation_steps,
                    )
                    mean_loss += loss / args.gradient_accumulation_steps
                    continue
                output = model(input_ids=ids, labels=ids, use_cache=False)
                (output.loss / args.gradient_accumulation_steps).backward()
                mean_loss += float(output.loss.detach()) / args.gradient_accumulation_steps
            norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(mean_loss)
            completed = step + 1
            print(f"step={completed} loss={mean_loss:.6f} grad_norm={float(norm):.6f}", flush=True)
            if completed == args.steps or (args.checkpoint_every and completed % args.checkpoint_every == 0):
                model.save_training_checkpoint(
                    args.output / f"checkpoint-{completed}",
                    optimizer,
                    step=completed,
                    metadata=dict(training_config=training_config, losses=losses),
                )
        if start_step == args.steps:
            model.save_training_checkpoint(
                args.output / f"checkpoint-{start_step}",
                optimizer,
                step=start_step,
                metadata=dict(training_config=training_config, losses=losses),
            )
        model.save_pretrained(args.output)
        (args.output / "training.json").write_text(
            json.dumps(
                {
                    "model": args.model,
                    "steps": args.steps,
                    "losses": losses,
                    "trainable_parameters": sum(p.numel() for p in parameters),
                    "elapsed_s": time.perf_counter() - start,
                    "seed": args.seed,
                    "gradient_accumulation_steps": args.gradient_accumulation_steps,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        model.remote_layers.sequence_manager.shutdown()


def train_on_workers(model, chunks, args):
    from bloombee.client.lora_worker_train import WorkerLoRATrainer

    def batch(chain, step):  # deterministic, so a step redone after a failure sees the same data
        generator = torch.Generator().manual_seed(args.seed * 1000003 + step * args.worker_chains + chain)
        return chunks[torch.randint(len(chunks), (args.batch_size,), generator=generator)]

    trainer = WorkerLoRATrainer(
        model, chains=args.worker_chains, micro_batches=min(args.micro_batches, args.batch_size), lr=args.lr,
        sync_period=args.sync_period, sync_mode=args.sync_mode, quorum=args.quorum,
        codec=args.boundary_compression, seed=args.seed, grad_scale=args.grad_scale,
    )  # fmt: skip
    start = time.perf_counter()
    try:
        history = trainer.fit(batch, args.steps)
        trainer.pull_global()
    finally:
        trainer.close()
    for record in history["steps"]:
        print(f"chain={record['chain']} step={record['step'] + 1} loss={record['loss']:.6f}", flush=True)
    model.save_pretrained(args.output)
    (args.output / "training.json").write_text(
        json.dumps(
            dict(
                model=args.model, steps=args.steps, chains=args.worker_chains, sync_period=args.sync_period,
                losses=history["steps"], syncs=len(history["syncs"]), recoveries=history["recoveries"],
                elapsed_s=time.perf_counter() - start, seed=args.seed,
            ),
            indent=2,
        )  # fmt: skip
        + "\n"
    )


if __name__ == "__main__":
    main()
