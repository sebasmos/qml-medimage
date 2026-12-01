# Same-node multi-GPU series on L40S (their MPI scheme, synthetic data)

## Node node4503: series read for the verdict

| q | N | GPUs | rep | node (GPU) | total s | contraction s | speed-up vs same-node 1-GPU median | efficiency | largest difference to the 1-GPU kernel | note |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 400 | 1 | 1 | node4503 (NVIDIA L40S) | 1131.5 | 935.3 | 1.00 | 1.000 | - |  |
| 64 | 400 | 1 | 2 | node4503 (NVIDIA L40S) | 1131.5 | 936.4 | 1.00 | 1.000 | 0.0e+00 |  |
| 64 | 400 | 1 | 3 | node4503 (NVIDIA L40S) | 1129.8 | 936.2 | 1.00 | 1.002 | 0.0e+00 |  |
| 64 | 400 | 2 | 1 | node4503 (NVIDIA L40S) | 571.6 | 465.9 | 1.98 | 0.990 | 0.0e+00 |  |
| 64 | 400 | 2 | 2 | node4503 (NVIDIA L40S) | 574.0 | 466.3 | 1.97 | 0.986 | 0.0e+00 |  |
| 64 | 400 | 2 | 3 | node4503 (NVIDIA L40S) | 571.6 | 465.8 | 1.98 | 0.990 | 0.0e+00 |  |
| 64 | 400 | 4 | 1 | node4503 (NVIDIA L40S) | 287.7 | 233.2 | 3.93 | 0.983 | 0.0e+00 |  |
| 64 | 400 | 4 | 2 | node4503 (NVIDIA L40S) | 286.2 | 232.9 | 3.95 | 0.988 | 0.0e+00 |  |
| 64 | 400 | 4 | 3 | node4503 (NVIDIA L40S) | 287.7 | 233.3 | 3.93 | 0.983 | 0.0e+00 |  |
| 128 | 200 | 1 | 1 | node4503 (NVIDIA L40S) | 566.5 | 470.5 | 1.00 | 1.001 | - |  |
| 128 | 200 | 1 | 2 | node4503 (NVIDIA L40S) | 569.0 | 470.6 | 1.00 | 0.996 | 0.0e+00 |  |
| 128 | 200 | 1 | 3 | node4503 (NVIDIA L40S) | 566.8 | 469.8 | 1.00 | 1.000 | 0.0e+00 |  |
| 128 | 200 | 2 | 1 | node4503 (NVIDIA L40S) | 288.3 | 236.0 | 1.97 | 0.983 | 0.0e+00 |  |
| 128 | 200 | 2 | 2 | node4503 (NVIDIA L40S) | 287.7 | 235.5 | 1.97 | 0.985 | 0.0e+00 |  |
| 128 | 200 | 2 | 3 | node4503 (NVIDIA L40S) | 287.7 | 236.6 | 1.97 | 0.985 | 0.0e+00 |  |
| 128 | 200 | 4 | 1 | node4503 (NVIDIA L40S) | 145.9 | 118.0 | 3.89 | 0.972 | 0.0e+00 |  |
| 128 | 200 | 4 | 2 | node4503 (NVIDIA L40S) | 147.0 | 118.5 | 3.86 | 0.964 | 0.0e+00 |  |
| 128 | 200 | 4 | 3 | node4503 (NVIDIA L40S) | 146.8 | 118.6 | 3.86 | 0.965 | 0.0e+00 |  |

q = 64, N = 400: 1-GPU median 1131.5 s (n = 3, largest/smallest 1.002), 2-GPU median 571.6 s, 4-GPU median 287.7 s; same-node 4-GPU speed-up 3.93 (efficiency 0.983), 2-GPU speed-up 1.98.
q = 128, N = 200: 1-GPU median 566.8 s (n = 3, largest/smallest 1.005), 2-GPU median 287.7 s, 4-GPU median 146.8 s; same-node 4-GPU speed-up 3.86 (efficiency 0.965), 2-GPU speed-up 1.97.

## Reading by the rule fixed in RUNBOOK.md

**Primary rule (4-GPU speed-up of at least 3.6 in both configurations, 1-GPU repeats within 15 percent): holds on L40S, node node4503.**

Second rule (2-GPU speed-up of at least 1.8 in both configurations): holds.

Runs with an efficiency above 1.05 against the same-node median: none.

Complete series: node4503. Incomplete series: none.
