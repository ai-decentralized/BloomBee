#!/usr/bin/env bash
set -u

cd /home/tobuso/study-nsu/BloomBee-Enterprise

for run in 1 2 3; do
  echo "=== run $run (batch 32, client on GPU) ==="
  timeout 240s docker run --rm --gpus all --network host \
    -e HF_HOME=/opt/hf \
    -v /srv/hf:/opt/hf \
    -v /home/tobuso/study-nsu/BloomBee-Enterprise/src/bloombee:/usr/local/lib/python3.11/site-packages/bloombee:ro \
    -v /home/tobuso/study-nsu/BloomBee-Enterprise/benchmarks/benchmark_inference.py:/bench.py:ro \
    bloombee:0.1.0-cu128 python3 /bench.py \
      --model Qwen/Qwen3-0.6B \
      --initial_peers /ip4/127.0.0.1/tcp/31340/p2p/QmQSvD17oZnWFJvv8Un6n1UVE4adQ1UjVCk9hjiifNGkBu \
      --dht_prefix lpbase \
      --torch_dtype float16 \
      --client_device cuda \
      --n_processes 1 \
      --seq_len 32 \
      --batch_size 32 \
      --warmup_steps 1 \
      --early_terminate_steps 32 \
      --token_log_every 0 2>&1 | grep -E 'Final result|out of memory|Error' | tail -2
done
