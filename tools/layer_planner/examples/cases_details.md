# Layer planner case results

### gemma_1fault_s1

policy: objective=latency, one_fault=True, min_utilization=0.0, S=1, replicas=2
primary: head_on_edge=False, latency=268.69 ms, bottleneck=18.70 ms, throughput≈3.72 tok/s, usable-VRAM utilization=58.1%..95.5%, total-VRAM utilization=56.3%..92.5%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n01 (10.0.0.10) | 0:4 | 16.85 | 0.00 | 92.0% | True | False |
| 2 | n02 (10.0.0.11) | 4:8 | 17.50 | 0.60 | 61.6% | False | False |
| 3 | n03 (10.0.0.12) | 8:12 | 17.50 | 0.60 | 61.6% | False | False |
| 4 | n04 (10.0.0.13) | 12:16 | 16.80 | 0.60 | 58.1% | False | False |
| 5 | n05 (10.0.0.14) | 16:20 | 17.50 | 0.60 | 61.6% | False | False |
| 6 | n06 (10.0.0.15) | 20:24 | 17.50 | 0.60 | 61.6% | False | False |
| 7 | n07 (10.0.0.16) | 24:28 | 16.80 | 0.60 | 58.1% | False | False |
| 8 | n08 (10.0.0.17) | 28:32 | 17.50 | 0.60 | 61.6% | False | False |
| 9 | n09 (10.0.0.18) | 32:36 | 17.50 | 0.60 | 61.6% | False | False |
| 10 | n10 (10.0.0.19) | 36:40 | 16.80 | 0.60 | 58.1% | False | False |
| 11 | n11 (10.0.0.20) | 40:44 | 17.50 | 0.60 | 61.6% | False | False |
| 12 | n12 (10.0.0.21) | 44:48 | 17.50 | 0.60 | 61.6% | False | False |
| 13 | n13 (10.0.0.22) | 48:52 | 16.80 | 0.60 | 58.1% | False | False |
| 14 | n14 (10.0.0.23) | 52:56 | 17.50 | 0.60 | 61.6% | False | False |
| 15 | n15 (10.0.0.24) | 56:60 | 18.70 | 0.60 | 95.5% | False | True |

recovery: 15 scenarios, worst throughput≈3.73 tok/s, head_on_edge in 0 of them

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### gemma_homogeneous_s1

policy: objective=latency, one_fault=False, min_utilization=0.0, S=1, replicas=2
primary: head_on_edge=False, latency=268.69 ms, bottleneck=18.70 ms, throughput≈3.72 tok/s, usable-VRAM utilization=58.1%..95.5%, total-VRAM utilization=56.3%..92.5%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n01 (10.0.0.10) | 0:4 | 16.85 | 0.00 | 92.0% | True | False |
| 2 | n02 (10.0.0.11) | 4:8 | 17.50 | 0.60 | 61.6% | False | False |
| 3 | n03 (10.0.0.12) | 8:12 | 17.50 | 0.60 | 61.6% | False | False |
| 4 | n04 (10.0.0.13) | 12:16 | 16.80 | 0.60 | 58.1% | False | False |
| 5 | n05 (10.0.0.14) | 16:20 | 17.50 | 0.60 | 61.6% | False | False |
| 6 | n06 (10.0.0.15) | 20:24 | 17.50 | 0.60 | 61.6% | False | False |
| 7 | n07 (10.0.0.16) | 24:28 | 16.80 | 0.60 | 58.1% | False | False |
| 8 | n08 (10.0.0.17) | 28:32 | 17.50 | 0.60 | 61.6% | False | False |
| 9 | n09 (10.0.0.18) | 32:36 | 17.50 | 0.60 | 61.6% | False | False |
| 10 | n10 (10.0.0.19) | 36:40 | 16.80 | 0.60 | 58.1% | False | False |
| 11 | n11 (10.0.0.20) | 40:44 | 17.50 | 0.60 | 61.6% | False | False |
| 12 | n12 (10.0.0.21) | 44:48 | 17.50 | 0.60 | 61.6% | False | False |
| 13 | n13 (10.0.0.22) | 48:52 | 16.80 | 0.60 | 58.1% | False | False |
| 14 | n14 (10.0.0.23) | 52:56 | 17.50 | 0.60 | 61.6% | False | False |
| 15 | n15 (10.0.0.24) | 56:60 | 18.70 | 0.60 | 95.5% | False | True |

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### gemma_homogeneous_s4

policy: objective=throughput, one_fault=False, min_utilization=0.0, S=4, replicas=4
primary: head_on_edge=False, latency=268.69 ms, bottleneck=21.00 ms, throughput≈14.89 tok/s, usable-VRAM utilization=64.6%..98.4%, total-VRAM utilization=62.6%..95.4%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n01 (10.0.0.10) | 0:4 | 16.85 | 0.00 | 98.4% | True | False |
| 2 | n02 (10.0.0.11) | 4:8 | 17.50 | 0.60 | 69.7% | False | False |
| 3 | n03 (10.0.0.12) | 8:12 | 17.50 | 0.60 | 69.7% | False | False |
| 4 | n04 (10.0.0.13) | 12:16 | 16.80 | 0.60 | 64.6% | False | False |
| 5 | n05 (10.0.0.14) | 16:20 | 17.50 | 0.60 | 69.7% | False | False |
| 6 | n06 (10.0.0.15) | 20:24 | 17.50 | 0.60 | 69.7% | False | False |
| 7 | n07 (10.0.0.16) | 24:28 | 16.80 | 0.60 | 64.6% | False | False |
| 8 | n08 (10.0.0.17) | 28:32 | 17.50 | 0.60 | 69.7% | False | False |
| 9 | n09 (10.0.0.18) | 32:36 | 17.50 | 0.60 | 69.7% | False | False |
| 10 | n10 (10.0.0.19) | 36:40 | 16.80 | 0.60 | 64.6% | False | False |
| 11 | n11 (10.0.0.20) | 40:44 | 17.50 | 0.60 | 69.7% | False | False |
| 12 | n12 (10.0.0.21) | 44:48 | 17.50 | 0.60 | 69.7% | False | False |
| 13 | n13 (10.0.0.22) | 48:53 | 21.00 | 0.60 | 78.8% | False | False |
| 14 | n14 (10.0.0.23) | 53:57 | 17.50 | 0.60 | 69.7% | False | False |
| 15 | n15 (10.0.0.24) | 57:60 | 14.50 | 0.60 | 89.3% | False | True |

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### gemma_homogeneous_s7

policy: objective=throughput, one_fault=False, min_utilization=0.0, S=7, replicas=7
primary: head_on_edge=False, latency=268.69 ms, bottleneck=21.70 ms, throughput≈26.05 tok/s, usable-VRAM utilization=74.3%..99.0%, total-VRAM utilization=71.9%..95.9%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n01 (10.0.0.10) | 0:3 | 12.65 | 0.00 | 91.5% | True | False |
| 2 | n02 (10.0.0.11) | 3:7 | 17.50 | 0.60 | 81.7% | False | False |
| 3 | n03 (10.0.0.12) | 7:11 | 16.80 | 0.60 | 74.3% | False | False |
| 4 | n04 (10.0.0.13) | 11:15 | 17.50 | 0.60 | 81.7% | False | False |
| 5 | n05 (10.0.0.14) | 15:19 | 17.50 | 0.60 | 81.7% | False | False |
| 6 | n06 (10.0.0.15) | 19:23 | 16.80 | 0.60 | 74.3% | False | False |
| 7 | n07 (10.0.0.16) | 23:27 | 17.50 | 0.60 | 81.7% | False | False |
| 8 | n08 (10.0.0.17) | 27:31 | 17.50 | 0.60 | 81.7% | False | False |
| 9 | n09 (10.0.0.18) | 31:35 | 16.80 | 0.60 | 74.3% | False | False |
| 10 | n10 (10.0.0.19) | 35:39 | 17.50 | 0.60 | 81.7% | False | False |
| 11 | n11 (10.0.0.20) | 39:43 | 17.50 | 0.60 | 81.7% | False | False |
| 12 | n12 (10.0.0.21) | 43:47 | 16.80 | 0.60 | 74.3% | False | False |
| 13 | n13 (10.0.0.22) | 47:52 | 21.70 | 0.60 | 98.4% | False | False |
| 14 | n14 (10.0.0.23) | 52:57 | 21.70 | 0.60 | 98.4% | False | False |
| 15 | n15 (10.0.0.24) | 57:60 | 14.50 | 0.60 | 99.0% | False | True |

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### gemma_homogeneous_s8_infeasible

policy: objective=throughput, one_fault=False, min_utilization=0.0, S=8, replicas=8

infeasible:
- No feasible primary placement for the requested policy.

### gemma_min_utilization_90

policy: objective=throughput, one_fault=True, min_utilization=0.9, S=4, replicas=4

infeasible:
- No feasible primary placement for the requested policy.

### gemma_min_utilization_90_s7

policy: objective=throughput, one_fault=False, min_utilization=0.9, S=7, replicas=7

infeasible:
- No feasible primary placement for the requested policy.

### hetero_gpu_speed

policy: objective=throughput, one_fault=False, min_utilization=0.0, S=2, replicas=2
primary: head_on_edge=False, latency=180.97 ms, bottleneck=39.20 ms, throughput≈11.05 tok/s, usable-VRAM utilization=15.7%..98.8%, total-VRAM utilization=15.4%..96.7%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n05 (10.0.0.14) | 0:6 | 25.95 | 0.00 | 79.6% | True | False |
| 2 | n07 (10.0.0.16) | 6:17 | 16.80 | 0.60 | 98.8% | False | False |
| 3 | n01 (10.0.0.10) | 17:18 | 8.00 | 0.60 | 15.7% | False | False |
| 4 | n03 (10.0.0.12) | 18:29 | 31.20 | 0.60 | 98.8% | False | False |
| 5 | n04 (10.0.0.13) | 29:39 | 28.80 | 0.60 | 92.8% | False | False |
| 6 | n06 (10.0.0.15) | 39:48 | 39.20 | 0.60 | 84.4% | False | False |
| 7 | n08 (10.0.0.17) | 48:59 | 16.80 | 0.60 | 98.8% | False | False |
| 8 | n02 (10.0.0.11) | 59:60 | 10.00 | 0.60 | 38.0% | False | True |

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### hetero_vram

policy: objective=throughput, one_fault=False, min_utilization=0.0, S=4, replicas=4
primary: head_on_edge=False, latency=163.47 ms, bottleneck=22.80 ms, throughput≈24.47 tok/s, usable-VRAM utilization=36.0%..98.4%, total-VRAM utilization=35.8%..95.4%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n04 (10.0.0.13) | 0:4 | 16.85 | 0.00 | 98.4% | True | False |
| 2 | n07 (10.0.0.16) | 4:18 | 21.90 | 0.60 | 72.4% | False | False |
| 3 | n06 (10.0.0.15) | 18:26 | 22.80 | 0.60 | 62.2% | False | False |
| 4 | n05 (10.0.0.14) | 26:34 | 22.80 | 0.60 | 83.4% | False | False |
| 5 | n08 (10.0.0.17) | 34:48 | 21.90 | 0.60 | 36.0% | False | False |
| 6 | n03 (10.0.0.12) | 48:52 | 16.80 | 0.60 | 64.6% | False | False |
| 7 | n02 (10.0.0.11) | 52:57 | 21.70 | 0.60 | 83.9% | False | False |
| 8 | n01 (10.0.0.10) | 57:60 | 14.50 | 0.60 | 89.3% | False | True |

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### network_topology

policy: objective=latency, one_fault=False, min_utilization=0.0, S=1, replicas=2
primary: head_on_edge=False, latency=177.62 ms, bottleneck=35.20 ms, throughput≈5.63 tok/s, usable-VRAM utilization=81.0%..97.6%, total-VRAM utilization=79.7%..96.1%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | a1 (10.0.0.21) | 0:12 | 34.44 | 0.00 | 97.6% | True | False |
| 2 | a2 (10.0.0.22) | 12:24 | 34.40 | 0.53 | 81.0% | False | False |
| 3 | a3 (10.0.0.23) | 24:36 | 34.40 | 0.53 | 81.0% | False | False |
| 4 | b1 (10.0.0.31) | 36:48 | 34.40 | 3.18 | 81.0% | False | False |
| 5 | b2 (10.0.0.32) | 48:60 | 35.20 | 0.53 | 97.6% | False | True |

warnings:
- GPU speed profiles are not marked as measured: rtx3060_12gb, rtx4060ti_8gb, rtx4070_12gb, rtx4090_24gb
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

### tied_embed_head_on_edge

policy: objective=latency, one_fault=False, min_utilization=0.0, S=1, replicas=2
primary: head_on_edge=True, latency=7.10 ms, bottleneck=5.00 ms, throughput≈140.87 tok/s, usable-VRAM utilization=71.2%..96.8%, total-VRAM utilization=69.0%..93.8%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n01 (10.0.0.10) | 0:1 | 1.40 | 0.00 | 96.8% | True | True |
| 2 | n02 (10.0.0.11) | 1:6 | 5.00 | 0.70 | 71.2% | False | False |

warnings:
- GPU speed profiles are not marked as measured: dense_gpu

### uneven_layers

policy: objective=throughput, one_fault=False, min_utilization=0.0, S=2, replicas=2
primary: head_on_edge=False, latency=71.02 ms, bottleneck=10.00 ms, throughput≈28.16 tok/s, usable-VRAM utilization=26.9%..73.0%, total-VRAM utilization=26.1%..70.7%

| stage | node | layers | comp ms | hop ms | GPU util | embed | head |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | n01 (10.0.0.10) | 0:1 | 5.10 | 0.00 | 52.9% | True | False |
| 2 | n02 (10.0.0.11) | 1:3 | 10.00 | 0.56 | 73.0% | False | False |
| 3 | n03 (10.0.0.12) | 3:8 | 10.00 | 0.56 | 40.5% | False | False |
| 4 | n04 (10.0.0.13) | 8:10 | 10.00 | 0.56 | 73.0% | False | False |
| 5 | n05 (10.0.0.14) | 10:14 | 8.00 | 0.56 | 33.7% | False | False |
| 6 | n06 (10.0.0.15) | 14:17 | 9.00 | 0.56 | 53.4% | False | False |
| 7 | n07 (10.0.0.16) | 17:20 | 6.00 | 0.56 | 26.9% | False | False |
| 8 | n08 (10.0.0.17) | 20:24 | 9.00 | 0.56 | 46.9% | False | True |

warnings:
- GPU speed profiles are not marked as measured: mixed_gpu
- Embedding and output head are tied but live on different workers; two copies of the embedding matrix are accounted for.

