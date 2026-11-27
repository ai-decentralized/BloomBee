"""How much quality does frozen-A LoRA cost, and what recovers it? (single GPU, HF + PEFT)

Trains the same base model on the same batches with several adapter settings and reports the
held-out loss of each. Variants are "r,mode,lr[,init]" with mode "full" or "frozen" and init
"kaiming" (PEFT's and utils/lora.frozen_a's) or "orthogonal" (frozen A with orthonormal rows).

  python benchmarks/frozen_a_study.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --data dolly.jsonl \\
      --variants 16,full,2e-4 16,frozen,2e-4 32,frozen,2e-4 16,frozen,2e-4,orthogonal --output study.json
"""

import argparse
import json
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True, help='JSONL {"text": ...}')
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokens = []
    needed = args.batch * (args.steps + args.eval_batches)
    for line in args.data.read_text().splitlines():
        tokens.extend(tokenizer(json.loads(line)["text"], add_special_tokens=False)["input_ids"])
        tokens.append(tokenizer.eos_token_id)
        if len(tokens) >= needed * args.seq * 2:
            break
    chunks = torch.tensor(tokens[: len(tokens) // args.seq * args.seq]).view(-1, args.seq)
    if len(chunks) < needed:
        raise ValueError(f"Data holds {len(chunks)} sequences; need {needed}")
    results = []
    for variant in args.variants:
        parts = variant.split(",")
        rank, mode, lr = int(parts[0]), parts[1], float(parts[2])
        init = parts[3] if len(parts) > 3 else "kaiming"
        for seed in args.seeds:
            # The same chunk order for every variant of a seed
            order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(seed))[:needed]
            data = chunks[order]
            train, held = data[: args.batch * args.steps], data[args.batch * args.steps :]
            torch.manual_seed(seed)
            base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, attn_implementation="sdpa")
            model = get_peft_model(
                base.cuda(),
                LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=args.targets.split(","), bias="none"),
            )
            trainable = []
            for name, parameter in model.named_parameters():
                if ".lora_" not in name:
                    continue
                parameter.data = parameter.data.float()
                if ".lora_A" in name and mode == "frozen":
                    parameter.requires_grad_(False)
                    if init == "orthogonal":  # orthonormal rows, scaled to the kaiming Frobenius norm x sqrt(3)
                        with torch.no_grad():
                            torch.nn.init.orthogonal_(parameter)
                else:
                    parameter.requires_grad_(True)
                    trainable.append(parameter)
            optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)

            @torch.no_grad()
            def evaluate():
                model.eval()
                total = sum(
                    float(model(input_ids=ids.cuda(), labels=ids.cuda(), use_cache=False).loss)
                    for ids in held.split(args.batch)
                )
                model.train()
                return total / args.eval_batches

            curve, started = [[0, round(evaluate(), 5)]], time.perf_counter()
            for step, ids in enumerate(train.split(args.batch), 1):
                ids = ids.cuda()
                optimizer.zero_grad(set_to_none=True)
                model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                if step % (args.steps // 4) == 0:
                    curve.append([step, round(evaluate(), 5)])
            results.append(
                dict(
                    variant=variant, rank=rank, mode=mode, lr=lr, init=init, seed=seed, eval_loss=curve[-1][1],
                    curve=curve, trainable=sum(p.numel() for p in trainable),
                    seconds=round(time.perf_counter() - started, 1),
                )  # fmt: skip
            )
            print(json.dumps(results[-1]), flush=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            del model, base, optimizer
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
