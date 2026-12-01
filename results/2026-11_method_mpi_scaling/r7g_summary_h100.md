# R7g H100: same-node repeats (their MPI scheme, synthetic data)

| q | N | GPUs | rep | node (GPU) | total s | speed-up vs same-node 1-GPU median | efficiency | note |
|---|---|---|---|---|---|---|---|---|
| 64 | 400 | 1 | 1 | node3409 (NVIDIA H100 80GB HBM3) | 528.2 | 1.00 | 0.997 |  |
| 64 | 400 | 1 | 2 | node3409 (NVIDIA H100 80GB HBM3) | 515.3 | 1.02 | 1.022 |  |
| 64 | 400 | 1 | 3 | node3409 (NVIDIA H100 80GB HBM3) | 526.8 | 1.00 | 1.000 |  |
| 64 | 400 | 2 | 1 | node3409 (NVIDIA H100 80GB HBM3) | 263.0 | 2.00 | 1.001 | efficiency above 1 |
| 64 | 400 | 2 | 2 | node3409 (NVIDIA H100 80GB HBM3) | 262.1 | 2.01 | 1.005 | efficiency above 1 |
| 64 | 400 | 2 | 3 | node3409 (NVIDIA H100 80GB HBM3) | 262.9 | 2.00 | 1.002 | efficiency above 1 |
| 64 | 400 | 4 | 1 | node3409 (NVIDIA H100 80GB HBM3) | 132.7 | 3.97 | 0.993 |  |
| 64 | 400 | 4 | 2 | node3409 (NVIDIA H100 80GB HBM3) | 132.7 | 3.97 | 0.993 |  |
| 64 | 400 | 4 | 3 | node3409 (NVIDIA H100 80GB HBM3) | 132.0 | 3.99 | 0.998 |  |
| 128 | 200 | 1 | 1 | node3409 (NVIDIA H100 80GB HBM3) | 261.9 | 0.99 | 0.994 |  |
| 128 | 200 | 1 | 2 | node3409 (NVIDIA H100 80GB HBM3) | 259.7 | 1.00 | 1.002 |  |
| 128 | 200 | 1 | 3 | node3409 (NVIDIA H100 80GB HBM3) | 260.4 | 1.00 | 1.000 |  |
| 128 | 200 | 2 | 1 | node3409 (NVIDIA H100 80GB HBM3) | 135.2 | 1.93 | 0.963 |  |
| 128 | 200 | 2 | 2 | node3409 (NVIDIA H100 80GB HBM3) | 133.9 | 1.95 | 0.973 |  |
| 128 | 200 | 2 | 3 | node3409 (NVIDIA H100 80GB HBM3) | 134.2 | 1.94 | 0.970 |  |
| 128 | 200 | 4 | 1 | node3409 (NVIDIA H100 80GB HBM3) | 68.6 | 3.80 | 0.950 |  |
| 128 | 200 | 4 | 2 | node3409 (NVIDIA H100 80GB HBM3) | 68.8 | 3.79 | 0.947 |  |
| 128 | 200 | 4 | 3 | node3409 (NVIDIA H100 80GB HBM3) | 68.6 | 3.80 | 0.949 |  |

q = 64, N = 400: nodes node3409; 1-GPU median 526.8 s (n = 3, largest/smallest 1.025), 2-GPU median 262.9 s, 4-GPU median 132.7 s; same-node 4-GPU speed-up 3.97 (efficiency 0.993), 2-GPU speed-up 2.00; 3.6 rule: holds.
q = 128, N = 200: nodes node3409; 1-GPU median 260.4 s (n = 3, largest/smallest 1.008), 2-GPU median 134.2 s, 4-GPU median 68.6 s; same-node 4-GPU speed-up 3.80 (efficiency 0.949), 2-GPU speed-up 1.94; 3.6 rule: holds.

**Reading by the pre-registered rule: the 3.6x rule at 4 GPUs holds on H100.**
