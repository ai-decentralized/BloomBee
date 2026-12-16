#!/usr/bin/env python3

import argparse
import multiprocessing as mp
from time import perf_counter
import logging

import numpy as np
import torch
from hivemind.utils.logging import get_logger
from transformers import AutoTokenizer

from bloombee import AutoDistributedModelForCausalLM
from bloombee.constants import DTYPE_MAP, PUBLIC_INITIAL_PEERS

logger = get_logger()

# Set logging level to INFO to see all debug messages
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", type=str, required=True, help="Model")
    parser.add_argument("--initial_peers", type=str, nargs="+", default=PUBLIC_INITIAL_PEERS, help="Initial peers")
    parser.add_argument("--dht_prefix", type=str, default=None, help="DHT prefix (required for private swarms with custom dht_prefix, e.g. 'gemma4')")
    parser.add_argument("--torch_dtype", type=str, default="float32", help="Torch dtype")
    parser.add_argument(
        "--client_device",
        type=str,
        default="cpu",
        help="Device to host the CLIENT side (embed + LMHead). Set to 'cuda' or 'cuda:N' for "
             "large-vocab families (Qwen3/Gemma-4) where the CPU LMHead matmul dominates decode latency. "
             "See README.client-placement.md",
    )
    parser.add_argument("--n_processes", type=str, default=1, help="Number of concurrent processes")
    parser.add_argument("--seq_len", type=int, default=2048, help="Number of tokens to generate (generation length)")
    parser.add_argument("--prompt_len", type=int, default=None, help="Desired prompt/prefill length in tokens (optional)")
    parser.add_argument("--warmup_steps", type=int, default=1, help="Number of warmup steps")
    parser.add_argument("--batch_size", type=int, default=1, help="Client batch size (sequences generated in parallel). Must not exceed the workers' "
             "--batch_size, and the fast path (BLOOMBEE_MONOLITHIC=1) refuses anything above 1: "
             "use --n_processes for aggregate throughput there.")
    parser.add_argument(
        "--early_terminate_steps",
        type=int,
        default=256,
        help="Early terminate after this many generated tokens; set <=0 to disable",
    )
    parser.add_argument(
        "--prompt_start_index",
        type=int,
        default=1,
        help="Starting index for prompt generation; default=1 avoids the degenerate 'Number 0' case",
    )
    parser.add_argument(
        "--prompt_template",
        type=str,
        default="Number {i}: ",
        help="Prompt template. Must contain '{i}', e.g. 'Number {i}: ' or 'Topic {i}: '",
    )
    parser.add_argument(
        "--token_log_every",
        type=int,
        default=8,
        help="Log generated tokens every N decode steps (<=0 logs only first/last step)",
    )
    parser.add_argument(
        "--log_all_tokens",
        action="store_true",
        help="Log generated tokens for every decode step (high-volume logs)",
    )
    parser.add_argument(
        "--use_server_to_server",
        type=lambda s: s.strip().lower() not in {"0", "false", "no", "off"},
        default=True,
        help="Let servers forward activations directly to the next server in the chain (default: True). "
             "Set to False to have the client mediate every hop itself instead — useful when a "
             "server-to-server relay hop is broken or unreachable even though client<->server works.",
    )
    args = parser.parse_args()

    if args.client_device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(
            f"--client_device {args.client_device} requires CUDA, but no NVIDIA GPU is visible in this process. "
            "Inside Docker, pass `--gpus all` to `docker run`; on bare metal, check the NVIDIA driver. "
            "Use `--client_device cpu` to keep the client on CPU."
        )

    if args.n_processes == "n_gpus":
        args.n_processes = torch.cuda.device_count()
    else:
        args.n_processes = int(args.n_processes)

    # Use spawn, not fork: by this point the parent already runs background
    # threads (HF hub I/O, torch). Forking then makes the child's hivemind DHT
    # subprocess inherit a held import lock and deadlock in
    # importlib._bootstrap.acquire before the swarm connection even starts.
    ctx = mp.get_context("spawn")
    pipe_recv, pipe_send = ctx.Pipe(duplex=False)
    processes = [ctx.Process(target=benchmark_inference, args=(i, args, pipe_send)) for i in range(args.n_processes)]
    for proc in processes:
        proc.start()
    for proc in processes:
        proc.join()

    results = [pipe_recv.recv() for _ in range(args.n_processes)]
    speeds = [r[0] for r in results]
    effective_speeds = [r[1] for r in results]
    avg_speed = np.mean(speeds)
    avg_effective_throughput = np.mean(effective_speeds)
    logger.info(f"Final result: throughput={avg_speed:.2f} tokens/sec/sequence, effective_throughput={avg_effective_throughput:.2f} tokens/sec")


@torch.inference_mode()
def benchmark_inference(process_idx, args, result_pipe):
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    # Using use_fast=False since LlamaTokenizerFast takes a long time to start, and we decode 1 token at a time anyway
    
    # Set pad_token for LLaMA tokenizer (required for batch padding)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f"Set pad_token to eos_token: {tokenizer.pad_token}")

    model_kwargs = dict(
        initial_peers=args.initial_peers,
        torch_dtype=DTYPE_MAP[args.torch_dtype],
        use_server_to_server=args.use_server_to_server,
    )
    if args.dht_prefix is not None:
        model_kwargs["dht_prefix"] = args.dht_prefix
    model = AutoDistributedModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.client_device != "cpu":
        model = model.to(args.client_device)
    logger.info(f"Created model: {process_idx=} {model.device=} (requested client_device={args.client_device})")

    # Prepare batch of prompts for benchmarking
    batch_size = getattr(args, 'batch_size', 1)
    
    # Use different prompts for each batch item to verify micro-batch correctness.
    # NOTE: Starting from 0 may trigger degenerate greedy output ("0000...") for some models.
    prompt_indices = [args.prompt_start_index + i for i in range(batch_size)]
    if "{i}" not in args.prompt_template:
        raise ValueError("--prompt_template must include '{i}' placeholder")
    prompts = [args.prompt_template.format(i=i) for i in prompt_indices]
    
    if args.prompt_len is None:
        encodings = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
        input_ids = encodings["input_ids"]
    else:
        target_prompt_length = args.prompt_len
        bos_token_id = tokenizer.bos_token_id
        filler_sentence = (
            " Advanced research explores interdisciplinary insights, collaborative innovation, "
            "scientific computation, trustworthy deployment, and sustainable engineering practices."
        )
        filler_tokens = tokenizer(filler_sentence, add_special_tokens=False)["input_ids"]
        if not filler_tokens:
            filler_tokens = [tokenizer.eos_token_id or tokenizer.pad_token_id or 0]
        processed = []
        for prompt in prompts:
            prompt_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            if bos_token_id is not None:
                full_tokens = [bos_token_id] + prompt_tokens
            else:
                full_tokens = prompt_tokens[:]
            if len(full_tokens) >= target_prompt_length:
                full_tokens = full_tokens[:target_prompt_length]
            else:
                while len(full_tokens) < target_prompt_length:
                    need = target_prompt_length - len(full_tokens)
                    full_tokens.extend(filler_tokens[:need])
            processed.append(full_tokens)
        input_ids = torch.tensor(processed, dtype=torch.long)
    
    if args.client_device != "cpu":
        input_ids = input_ids.to(args.client_device)
    logger.info(f"{process_idx=} Client batch_size={batch_size}, input_ids.shape={input_ids.shape}, device={input_ids.device}")
    for i, prompt in enumerate(prompts):
        logger.info(
            f"{process_idx=} batch[{i}] prompt: '{prompt}' "
            f"(prompt_index={prompt_indices[i]}, token_ids={input_ids[i].tolist()})"
        )
    temp_result_tokens = input_ids
    
    # Calculate max_length: prompt_length + number of tokens to generate
    prompt_length = input_ids.shape[1]
    if args.prompt_len is not None:
        target_prompt_length = args.prompt_len
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if target_prompt_length < prompt_length:
            input_ids = input_ids[:, :target_prompt_length]
        elif target_prompt_length > prompt_length:
            extra = target_prompt_length - prompt_length
            pad_block = torch.full((batch_size, extra), pad_token_id, dtype=input_ids.dtype)
            input_ids = torch.cat([input_ids, pad_block], dim=1)
        prompt_length = target_prompt_length
        temp_result_tokens = input_ids
        logger.info(f"{process_idx=} adjusted prompt_length to {prompt_length} tokens")

    requested_seq_len = int(args.seq_len)
    early_terminate_steps = int(getattr(args, "early_terminate_steps", 0))
    if early_terminate_steps > 0:
        decode_target_steps = min(requested_seq_len, early_terminate_steps)
    else:
        decode_target_steps = requested_seq_len
    if decode_target_steps <= 0:
        raise ValueError("decode_target_steps must be > 0")

    # Reserve cache for the full requested sequence length, but optionally stop
    # the benchmark loop early for shorter experimental runs.
    total_max_length = prompt_length + requested_seq_len
    logger.info(
        f"{process_idx=} prompt_length={prompt_length}, requested_seq_len={requested_seq_len}, "
        f"decode_target_steps={decode_target_steps}, reserved_max_length={total_max_length}"
    )
    
    step_times = []
    step_latencies = []  # Client-observed end-to-end per-step latencies
    
    start_time = perf_counter()
    
    with model.transformer.h.inference_session(max_length=total_max_length) as sess:
        logger.info(f"{process_idx=} Created inference session with max_length={total_max_length}")
        logger.info(
            f"[BENCHMARK_START] Process={process_idx} | BatchSize={batch_size} | "
            f"RequestedSeqLen={requested_seq_len} | DecodeTargetSteps={decode_target_steps}"
        )
        
        for step in range(decode_target_steps):
            step_start_time = perf_counter()
            
            # For the first step, pass input_ids; for subsequent steps, generate() will use session state
            if step == 0:
                logger.info(f"{process_idx=} {step=} First step, passing input_ids.shape={input_ids.shape}")
                outputs = model.generate(input_ids, max_new_tokens=1, session=sess)
            else:
                logger.debug(f"{process_idx=} {step=} Subsequent step, using session state")
                outputs = model.generate(max_new_tokens=1, session=sess)
            
            step_end_time = perf_counter()
            step_latency_ms = (step_end_time - step_start_time) * 1000
            step_latencies.append(step_latency_ms)
            
            # Enhanced logging for cross-GPU analysis
            logger.info(f"[STEP_LATENCY] Process={process_idx} | Step={step} | "
                       f"Latency={step_latency_ms:.2f}ms | BatchSize={batch_size}")
            logger.debug(f"{process_idx=} {step=} After generate, outputs.shape={outputs.shape}")
            
            # Log generated tokens for all sequences in the batch
            log_step_tokens = (
                args.log_all_tokens
                or step < 2
                or step == decode_target_steps - 1
                or (args.token_log_every > 0 and step % args.token_log_every == 0)
            )
            if log_step_tokens:
                for batch_idx in range(outputs.shape[0]):
                    new_token_id = outputs[batch_idx][-1].item()
                    new_token_text = tokenizer.decode([new_token_id])
                    logger.info(
                        f"[TOKEN] process={process_idx} step={step} batch[{batch_idx}] "
                        f"token='{new_token_text}' id={new_token_id}"
                    )
            
            temp_result_tokens = torch.cat([temp_result_tokens, outputs[:, -1:]], dim=1)

            if step >= args.warmup_steps:
                step_times.append(perf_counter() - step_start_time)
                speed = 1 / np.mean(step_times)
                # Report speed per sequence (total tokens / time) 
                effective_speed = speed * batch_size
                logger.info(f"{process_idx=} {step=} {speed=:.2f} tokens/sec/sequence, effective={effective_speed:.2f} tokens/sec")
                
            if (step + 1) >= decode_target_steps:
                speed_now = (1 / np.mean(step_times)) if step_times else 0.0
                effective_speed_now = speed_now * batch_size
                if decode_target_steps < requested_seq_len:
                    logger.info(
                        f"[EARLY_TERMINATE] Process={process_idx} | ReachedSteps={step + 1} | "
                        f"TargetSteps={decode_target_steps} | RequestedSeqLen={requested_seq_len} | "
                        f"throughput={speed_now:.2f} tokens/sec/sequence | "
                        f"effective_throughput={effective_speed_now:.2f} tokens/sec"
                    )
                break
        
        # Calculate and log statistics
        warmup_latencies = step_latencies[args.warmup_steps:]
        
        if warmup_latencies:
            mean_latency = np.mean(warmup_latencies)
            median_latency = np.median(warmup_latencies)
            p95_latency = np.percentile(warmup_latencies, 95)
            p99_latency = np.percentile(warmup_latencies, 99)
            min_latency = np.min(warmup_latencies)
            max_latency = np.max(warmup_latencies)
            
            logger.info(f"\n{'='*80}")
            logger.info(f"[PERFORMANCE_SUMMARY] Process={process_idx}")
            logger.info(f"{'='*80}")
            
            # Overall Latency Summary
            logger.info(f"[OVERALL_LATENCY]")
            logger.info(f"  Mean:   {mean_latency:.2f}ms")
            logger.info(f"  Median: {median_latency:.2f}ms")
            logger.info(f"  P95:    {p95_latency:.2f}ms")
            logger.info(f"  P99:    {p99_latency:.2f}ms")
            logger.info(f"  Min:    {min_latency:.2f}ms")
            logger.info(f"  Max:    {max_latency:.2f}ms")
            logger.info(f"\n[CLIENT_METRIC_NOTE]")
            logger.info("  The latency above is client-observed end-to-end step latency.")
            logger.info("  Use server [PAPER_TIMING_TABLE] / [PIPELINE_GPU2GPU] for per-stage transport breakdown.")
            
            logger.info(f"{'='*80}\n")
    
    # Calculate final throughput and effective throughput
    end_time = perf_counter()
    logger.info(f"[BENCHMARK_END] Process={process_idx} | TotalTime={end_time - start_time:.4f} seconds")
    if step_times:
        speed = 1 / np.mean(step_times)
    else:
        # Fallback if no steps were measured (shouldn't happen in normal operation)
        speed = 0.0
    effective_speed = speed * batch_size
    
    # Show final generated text for each batch
    logger.info(f"\n{'='*80}")
    logger.info(f"[FINAL RESULTS] {process_idx=}")
    logger.info(f"{'='*80}")
    for batch_idx in range(temp_result_tokens.shape[0]):
        full_text = tokenizer.decode(temp_result_tokens[batch_idx], skip_special_tokens=True)
        logger.info(f"\nbatch[{batch_idx}] Full generated text:\n{full_text}\n, total tokens: {temp_result_tokens[batch_idx]}")
    logger.info(f"{'='*80}\n")
    
    result_pipe.send((speed, effective_speed))


if __name__ == "__main__":
    main()
