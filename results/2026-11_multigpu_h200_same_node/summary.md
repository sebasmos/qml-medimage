# Same-node multi-GPU series on H200 (their MPI scheme, synthetic data)

## Node node5001: series read for the verdict

| q | N | GPUs | rep | node (GPU) | total s | contraction s | speed-up vs same-node 1-GPU median | efficiency | largest difference to the 1-GPU kernel | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 400 | 1 | 1 | node5001 (NVIDIA H200) | 511.2 | 345.2 | 0.99 | 0.988 | - |  |
| 64 | 400 | 1 | 2 | node5001 (NVIDIA H200) | 504.2 | 341.2 | 1.00 | 1.002 | 0.0e+00 |  |
| 64 | 400 | 1 | 3 | node5001 (NVIDIA H200) | 505.2 | 336.3 | 1.00 | 1.000 | 0.0e+00 |  |
| 64 | 400 | 2 | 1 | node5001 (NVIDIA H200) | 250.2 | 167.9 | 2.02 | 1.009 | 0.0e+00 | efficiency above 1 |
| 64 | 400 | 2 | 2 | node5001 (NVIDIA H200) | 253.7 | 168.7 | 1.99 | 0.996 | 0.0e+00 |  |
| 64 | 400 | 2 | 3 | node5001 (NVIDIA H200) | 250.5 | 168.6 | 2.02 | 1.008 | 0.0e+00 | efficiency above 1 |
| 64 | 400 | 4 | 1 | node5001 (NVIDIA H200) | 123.6 | 81.7 | 4.09 | 1.022 | 0.0e+00 | efficiency above 1 |
| 64 | 400 | 4 | 2 | node5001 (NVIDIA H200) | 125.7 | 82.4 | 4.02 | 1.005 | 0.0e+00 | efficiency above 1 |
| 64 | 400 | 4 | 3 | node5001 (NVIDIA H200) | 128.1 | 84.5 | 3.94 | 0.986 | 0.0e+00 |  |
| 128 | 200 | 1 | 1 | node5001 (NVIDIA H200) | 250.9 | 168.6 | 1.00 | 1.003 | - |  |
| 128 | 200 | 1 | 2 | node5001 (NVIDIA H200) | 251.7 | 172.6 | 1.00 | 1.000 | 0.0e+00 |  |
| 128 | 200 | 1 | 3 | node5001 (NVIDIA H200) | 252.5 | 170.1 | 1.00 | 0.997 | 0.0e+00 |  |
| 128 | 200 | 2 | 1 | node5001 (NVIDIA H200) | 127.3 | 86.0 | 1.98 | 0.988 | 0.0e+00 |  |
| 128 | 200 | 2 | 2 | node5001 (NVIDIA H200) | 126.9 | 86.0 | 1.98 | 0.991 | 0.0e+00 |  |
| 128 | 200 | 2 | 3 | node5001 (NVIDIA H200) | 127.6 | 86.4 | 1.97 | 0.986 | 0.0e+00 |  |
| 128 | 200 | 4 | 1 | node5001 (NVIDIA H200) | 65.8 | 44.1 | 3.83 | 0.956 | 0.0e+00 |  |
| 128 | 200 | 4 | 2 | node5001 (NVIDIA H200) | 67.6 | 44.4 | 3.72 | 0.931 | 0.0e+00 |  |
| 128 | 200 | 4 | 3 | node5001 (NVIDIA H200) | 66.8 | 44.6 | 3.77 | 0.942 | 0.0e+00 |  |

q = 64, N = 400: 1-GPU median 505.2 s (n = 3, largest/smallest 1.014), 2-GPU median 250.5 s, 4-GPU median 125.7 s; same-node 4-GPU speed-up 4.02 (efficiency 1.005), 2-GPU speed-up 2.02.
q = 128, N = 200: 1-GPU median 251.7 s (n = 3, largest/smallest 1.006), 2-GPU median 127.3 s, 4-GPU median 66.8 s; same-node 4-GPU speed-up 3.77 (efficiency 0.942), 2-GPU speed-up 1.98.

## Reading by the rule fixed in RUNBOOK.md

**Primary rule (4-GPU speed-up of at least 3.6 in both configurations, 1-GPU repeats within 15 percent): holds on H200, node node5001.**

Second rule (2-GPU speed-up of at least 1.8 in both configurations): holds.

Runs with an efficiency above 1.05 against the same-node median: none.

Complete series: node5001. Incomplete series: none.
