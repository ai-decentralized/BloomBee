| case | feasible | objective | S | head_on_edge | latency ms | bottleneck ms | throughput est. | min util (usable) | max util (usable) | min util (total) | max util (total) | recovery | worst recovery | solve s |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gemma_1fault_s1 | True | latency | 1 | False | 268.69 | 18.7 | 3.72 | 0.5812 | 0.9546 | 0.5631 | 0.9247 | 15 | 3.73 | 0.093 |
| gemma_homogeneous_s1 | True | latency | 1 | False | 268.69 | 18.7 | 3.72 | 0.5812 | 0.9546 | 0.5631 | 0.9247 | 0 | None | 0.008 |
| gemma_homogeneous_s4 | True | throughput | 4 | False | 268.69 | 21.0 | 14.89 | 0.6457 | 0.9845 | 0.6256 | 0.9537 | 0 | None | 0.013 |
| gemma_homogeneous_s7 | True | throughput | 7 | False | 268.69 | 21.7 | 26.05 | 0.7425 | 0.9899 | 0.7193 | 0.959 | 0 | None | 0.012 |
| gemma_homogeneous_s8_infeasible | False | throughput | 8 | None | None | None | None | None | None | None | None | 0 | None | 0.01 |
| gemma_min_utilization_90 | False | throughput | 4 | None | None | None | None | None | None | None | None | 0 | None | 0.004 |
| gemma_min_utilization_90_s7 | False | throughput | 7 | None | None | None | None | None | None | None | None | 0 | None | 0.004 |
| hetero_gpu_speed | True | throughput | 2 | False | 180.97 | 39.2 | 11.05 | 0.157 | 0.9878 | 0.1537 | 0.9672 | 0 | None | 0.982 |
| hetero_vram | True | throughput | 4 | False | 163.47 | 22.8 | 24.47 | 0.3601 | 0.9845 | 0.3583 | 0.9537 | 0 | None | 0.59 |
| network_topology | True | latency | 1 | False | 177.62 | 35.2 | 5.63 | 0.8096 | 0.9763 | 0.797 | 0.961 | 0 | None | 0.345 |
| tied_embed_head_on_edge | True | latency | 1 | True | 7.1 | 5.0 | 140.87 | 0.7122 | 0.9682 | 0.6899 | 0.938 | 0 | None | 0.0 |
| uneven_layers | True | throughput | 2 | False | 71.02 | 10.0 | 28.16 | 0.269 | 0.7299 | 0.2606 | 0.7071 | 0 | None | 0.002 |
