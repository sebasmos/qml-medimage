# R7h A6000: same-node repeats (their MPI scheme, synthetic data)

| q | N | GPUs | rep | node (GPU) | total s | speed-up vs same-node 1-GPU median | efficiency | note |
|---|---|---|---|---|---|---|---|---|
| 64 | 400 | 1 | 1 | node3800 (NVIDIA RTX A6000) | 1543.1 | 0.99 | 0.994 |  |
| 64 | 400 | 1 | 2 | node3800 (NVIDIA RTX A6000) | 1533.6 | 1.00 | 1.000 |  |
| 64 | 400 | 1 | 3 | node3800 (NVIDIA RTX A6000) | 1531.6 | 1.00 | 1.001 |  |
| 64 | 400 | 2 | 1 | node3800 (NVIDIA RTX A6000) | 768.3 | 2.00 | 0.998 |  |
| 64 | 400 | 2 | 2 | node3800 (NVIDIA RTX A6000) | 768.7 | 2.00 | 0.998 |  |
| 64 | 400 | 2 | 3 | node3800 (NVIDIA RTX A6000) | 766.1 | 2.00 | 1.001 | efficiency above 1 |
| 64 | 400 | 4 | 1 | node3800 (NVIDIA RTX A6000) | 389.9 | 3.93 | 0.983 |  |
| 64 | 400 | 4 | 2 | node3800 (NVIDIA RTX A6000) | 390.3 | 3.93 | 0.982 |  |
| 64 | 400 | 4 | 3 | node3800 (NVIDIA RTX A6000) | 385.0 | 3.98 | 0.996 |  |
| 128 | 200 | 1 | 1 | node3800 (NVIDIA RTX A6000) | 757.9 | 1.00 | 1.000 |  |
| 128 | 200 | 1 | 2 | node3800 (NVIDIA RTX A6000) | 767.1 | 0.99 | 0.988 |  |
| 128 | 200 | 1 | 3 | node3800 (NVIDIA RTX A6000) | 757.4 | 1.00 | 1.001 |  |
| 128 | 200 | 2 | 1 | node3800 (NVIDIA RTX A6000) | 386.5 | 1.96 | 0.980 |  |
| 128 | 200 | 2 | 2 | node3800 (NVIDIA RTX A6000) | 388.7 | 1.95 | 0.975 |  |
| 128 | 200 | 2 | 3 | node3800 (NVIDIA RTX A6000) | 386.6 | 1.96 | 0.980 |  |
| 128 | 200 | 4 | 1 | node3800 (NVIDIA RTX A6000) | 198.0 | 3.83 | 0.957 |  |
| 128 | 200 | 4 | 2 | node3800 (NVIDIA RTX A6000) | 198.7 | 3.81 | 0.954 |  |
| 128 | 200 | 4 | 3 | node3800 (NVIDIA RTX A6000) | 199.1 | 3.81 | 0.952 |  |

q = 64, N = 400: nodes node3800; 1-GPU median 1533.6 s (n = 3, largest/smallest 1.008), 2-GPU median 768.3 s, 4-GPU median 389.9 s; same-node 4-GPU speed-up 3.93 (efficiency 0.983), 2-GPU speed-up 2.00; 3.6 rule: holds.
q = 128, N = 200: nodes node3800; 1-GPU median 757.9 s (n = 3, largest/smallest 1.013), 2-GPU median 386.6 s, 4-GPU median 198.7 s; same-node 4-GPU speed-up 3.81 (efficiency 0.954), 2-GPU speed-up 1.96; 3.6 rule: holds.

**Reading by the pre-registered rule: the 3.6x rule at 4 GPUs holds on A6000.**
