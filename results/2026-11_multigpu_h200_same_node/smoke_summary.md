# Same-node multi-GPU series on SMOKE (their MPI scheme, synthetic data)

## Node node3100: series read for the verdict

| q | N | GPUs | rep | node (GPU) | total s | contraction s | speed-up vs same-node 1-GPU median | efficiency | largest difference to the 1-GPU kernel | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 12 | 1 | 1 | node3100 (NVIDIA H200) | 1.6 | 0.4 | 0.22 | 0.223 | - |  |
| 8 | 12 | 1 | 2 | node3100 (NVIDIA H200) | 0.3 | 0.1 | 1.02 | 1.020 | 0.0e+00 |  |
| 8 | 12 | 1 | 3 | node3100 (NVIDIA H200) | 0.4 | 0.1 | 1.00 | 1.000 | 0.0e+00 |  |
| 8 | 12 | 2 | 1 | node3100 (NVIDIA H200) | 0.5 | 0.1 | 0.68 | 0.342 | 0.0e+00 |  |
| 8 | 12 | 2 | 2 | node3100 (NVIDIA H200) | 0.5 | 0.1 | 0.66 | 0.332 | 0.0e+00 |  |
| 8 | 12 | 2 | 3 | node3100 (NVIDIA H200) | 0.5 | 0.1 | 0.69 | 0.344 | 0.0e+00 |  |
| 8 | 12 | 4 | 1 | node3100 (NVIDIA H200) | 0.8 | 0.1 | 0.44 | 0.109 | 0.0e+00 |  |
| 8 | 12 | 4 | 2 | node3100 (NVIDIA H200) | 0.8 | 0.1 | 0.43 | 0.108 | 0.0e+00 |  |
| 8 | 12 | 4 | 3 | node3100 (NVIDIA H200) | 0.8 | 0.1 | 0.43 | 0.108 | 0.0e+00 |  |

q = 8, N = 12: 1-GPU median 0.4 s (n = 3, largest/smallest 4.578), 2-GPU median 0.5 s, 4-GPU median 0.8 s; same-node 4-GPU speed-up 0.43 (efficiency 0.108), 2-GPU speed-up 0.68.

## Reading by the rule fixed in RUNBOOK.md

**Primary rule (4-GPU speed-up of at least 3.6 in both configurations, 1-GPU repeats within 15 percent): not decided on SMOKE, node node3100.**

Second rule (2-GPU speed-up of at least 1.8 in both configurations): not decided.

Runs with an efficiency above 1.05 against the same-node median: none.

Complete series: node3100. Incomplete series: none.
