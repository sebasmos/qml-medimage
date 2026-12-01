# Same-node multi-GPU series on SMOKE (their MPI scheme, synthetic data)

## Node node3504: series read for the verdict

| q | N | GPUs | rep | node (GPU) | total s | contraction s | speed-up vs same-node 1-GPU median | efficiency | largest difference to the 1-GPU kernel | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 12 | 1 | 1 | node3504 (NVIDIA L40S) | 1.7 | 0.4 | 0.26 | 0.256 | - |  |
| 8 | 12 | 1 | 2 | node3504 (NVIDIA L40S) | 0.4 | 0.1 | 1.00 | 1.000 | 0.0e+00 |  |
| 8 | 12 | 1 | 3 | node3504 (NVIDIA L40S) | 0.4 | 0.1 | 1.00 | 1.000 | 0.0e+00 |  |
| 8 | 12 | 2 | 1 | node3504 (NVIDIA L40S) | 0.6 | 0.1 | 0.77 | 0.383 | 0.0e+00 |  |
| 8 | 12 | 2 | 2 | node3504 (NVIDIA L40S) | 0.6 | 0.1 | 0.75 | 0.373 | 0.0e+00 |  |
| 8 | 12 | 2 | 3 | node3504 (NVIDIA L40S) | 0.6 | 0.1 | 0.76 | 0.381 | 0.0e+00 |  |
| 8 | 12 | 4 | 1 | node3504 (NVIDIA L40S) | 0.6 | 0.1 | 0.68 | 0.171 | 0.0e+00 |  |
| 8 | 12 | 4 | 2 | node3504 (NVIDIA L40S) | 0.7 | 0.1 | 0.65 | 0.162 | 0.0e+00 |  |
| 8 | 12 | 4 | 3 | node3504 (NVIDIA L40S) | 0.7 | 0.1 | 0.65 | 0.162 | 0.0e+00 |  |

q = 8, N = 12: 1-GPU median 0.4 s (n = 3, largest/smallest 3.900), 2-GPU median 0.6 s, 4-GPU median 0.7 s; same-node 4-GPU speed-up 0.65 (efficiency 0.162), 2-GPU speed-up 0.76.

## Reading by the rule fixed in RUNBOOK.md

**Primary rule (4-GPU speed-up of at least 3.6 in both configurations, 1-GPU repeats within 15 percent): not decided on SMOKE, node node3504.**

Second rule (2-GPU speed-up of at least 1.8 in both configurations): not decided.

Runs with an efficiency above 1.05 against the same-node median: none.

Complete series: node3504. Incomplete series: none.
