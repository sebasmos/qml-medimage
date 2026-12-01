# R7h-b L40S: same-node 1-GPU and 2-GPU repeats (their MPI scheme, synthetic data)

| q | N | GPUs | rep | node (GPU) | total s | speed-up vs same-node 1-GPU median | efficiency | note |
|---|---|---|---|---|---|---|---|---|
| 64 | 400 | 1 | 1 | node3507 (NVIDIA L40S) | 1105.7 | 1.00 | 0.997 |  |
| 64 | 400 | 1 | 2 | node3507 (NVIDIA L40S) | 1101.9 | 1.00 | 1.000 |  |
| 64 | 400 | 1 | 3 | node3507 (NVIDIA L40S) | 1101.4 | 1.00 | 1.000 |  |
| 64 | 400 | 2 | 1 | node3507 (NVIDIA L40S) | 560.7 | 1.97 | 0.983 |  |
| 64 | 400 | 2 | 2 | node3507 (NVIDIA L40S) | 561.0 | 1.96 | 0.982 |  |
| 64 | 400 | 2 | 3 | node3507 (NVIDIA L40S) | 560.5 | 1.97 | 0.983 |  |
| 128 | 200 | 1 | 1 | node3507 (NVIDIA L40S) | 552.4 | 1.00 | 1.003 |  |
| 128 | 200 | 1 | 2 | node3507 (NVIDIA L40S) | 553.8 | 1.00 | 1.000 |  |
| 128 | 200 | 1 | 3 | node3507 (NVIDIA L40S) | 559.3 | 0.99 | 0.990 |  |
| 128 | 200 | 2 | 1 | node3507 (NVIDIA L40S) | 282.4 | 1.96 | 0.981 |  |
| 128 | 200 | 2 | 2 | node3507 (NVIDIA L40S) | 281.3 | 1.97 | 0.984 |  |
| 128 | 200 | 2 | 3 | node3507 (NVIDIA L40S) | 282.1 | 1.96 | 0.982 |  |

q = 64, N = 400: nodes node3507; 1-GPU median 1101.9 s (n = 3, largest/smallest 1.004), 2-GPU median 560.7 s (n = 3); same-node 2-GPU speed-up 1.97 (efficiency 0.983); 2-GPU rule (at least 1.8): holds.
q = 128, N = 200: nodes node3507; 1-GPU median 553.8 s (n = 3, largest/smallest 1.012), 2-GPU median 282.1 s (n = 3); same-node 2-GPU speed-up 1.96 (efficiency 0.982); 2-GPU rule (at least 1.8): holds.

**Reading by the pre-registered rule: 2-GPU scaling (at least 1.8 in both configurations) holds on L40S. This tests 2-GPU scaling only, not the 4-GPU rule.**
