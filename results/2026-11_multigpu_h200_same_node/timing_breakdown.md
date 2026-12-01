# Stage breakdown of the same-node series on H200, node node5001

Descriptive. Written by `timing_breakdown.py` from `out/node5001/results.jsonl` and the worker log; the docstring of the script says what each column is. The decision rule of the series reads the row `total` only.

## q = 64, N = 400

| GPUs | phase | runs | median s | smallest s | largest s | share of the median total | ms per pair | speed-up | range over pairings of repeats | efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | total | 3 | 505.156 | 504.249 | 511.173 | 1.0000 | - | 1.00 | 0.99 to 1.01 | 1.000 |
| 1 | operand | 3 | 164.215 | 162.294 | 168.100 | 0.3251 | 2.058 | 1.00 | 0.97 to 1.04 | 1.000 |
| 1 | contract | 3 | 341.244 | 336.325 | 345.158 | 0.6755 | 4.276 | 1.00 | 0.97 to 1.03 | 1.000 |
| 1 | path | 3 | 0.651 | 0.627 | 1.686 | 0.0013 | - | 1.00 | 0.37 to 2.69 | 1.000 |
| 1 | exp | 3 | 0.083 | 0.079 | 0.105 | 0.0002 | - | - | - | - |
| 1 | gather | 3 | 0.002 | 0.002 | 0.009 | 0.0000 | - | - | - | - |
| 1 | operand_plus_contract | 3 | 504.425 | 503.538 | 509.373 | 0.9986 | 6.321 | 1.00 | 0.99 to 1.01 | 1.000 |
| 1 | run_wall_from_log | 3 | 520.000 | 519.000 | 539.000 | - | - | 1.00 | 0.96 to 1.04 | 1.000 |
| 1 | outside_timed_region | 3 | 14.844 | 14.751 | 27.827 | - | - | - | - | - |
| 2 | total | 3 | 250.521 | 250.233 | 253.663 | 1.0000 | - | 2.02 | 1.99 to 2.04 | 1.008 |
| 2 | operand | 3 | 81.555 | 81.189 | 84.226 | 0.3255 | 2.044 | 2.01 | 1.93 to 2.07 | 1.007 |
| 2 | contract | 3 | 168.590 | 167.942 | 168.678 | 0.6730 | 4.225 | 2.02 | 1.99 to 2.06 | 1.012 |
| 2 | path | 3 | 0.646 | 0.639 | 0.652 | 0.0026 | - | 1.01 | 0.96 to 2.64 | 0.504 |
| 2 | exp | 3 | 0.088 | 0.088 | 0.118 | 0.0004 | - | - | - | - |
| 2 | gather | 3 | 0.473 | 0.451 | 4.247 | 0.0019 | - | - | - | - |
| 2 | operand_plus_contract | 3 | 249.779 | 249.497 | 252.904 | 0.9970 | 6.260 | 2.02 | 1.99 to 2.04 | 1.010 |
| 2 | run_wall_from_log | 3 | 264.000 | 264.000 | 267.000 | - | - | 1.97 | 1.94 to 2.04 | 0.985 |
| 2 | outside_timed_region | 3 | 13.479 | 13.337 | 13.767 | - | - | - | - | - |
| 4 | total | 3 | 125.684 | 123.580 | 128.087 | 1.0000 | - | 4.02 | 3.94 to 4.14 | 1.005 |
| 4 | operand | 3 | 42.493 | 41.161 | 42.784 | 0.3381 | 2.130 | 3.86 | 3.79 to 4.08 | 0.966 |
| 4 | contract | 3 | 82.394 | 81.675 | 84.527 | 0.6556 | 4.130 | 4.14 | 3.98 to 4.23 | 1.035 |
| 4 | path | 3 | 0.671 | 0.645 | 0.690 | 0.0053 | - | 0.97 | 0.91 to 2.61 | 0.243 |
| 4 | exp | 3 | 0.105 | 0.098 | 0.105 | 0.0008 | - | - | - | - |
| 4 | gather | 3 | 0.064 | 0.036 | 0.215 | 0.0005 | - | - | - | - |
| 4 | operand_plus_contract | 3 | 124.887 | 122.836 | 127.311 | 0.9937 | 6.260 | 4.04 | 3.96 to 4.15 | 1.010 |
| 4 | run_wall_from_log | 3 | 147.000 | 137.000 | 158.000 | - | - | 3.54 | 3.28 to 3.93 | 0.884 |
| 4 | outside_timed_region | 3 | 18.913 | 13.420 | 32.316 | - | - | - | - | - |

## q = 128, N = 200

| GPUs | phase | runs | median s | smallest s | largest s | share of the median total | ms per pair | speed-up | range over pairings of repeats | efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | total | 3 | 251.659 | 250.932 | 252.527 | 1.0000 | - | 1.00 | 0.99 to 1.01 | 1.000 |
| 1 | operand | 3 | 81.061 | 77.841 | 81.139 | 0.3221 | 4.073 | 1.00 | 0.96 to 1.04 | 1.000 |
| 1 | contract | 3 | 170.121 | 168.604 | 172.560 | 0.6760 | 8.549 | 1.00 | 0.98 to 1.02 | 1.000 |
| 1 | path | 3 | 1.157 | 1.153 | 1.160 | 0.0046 | - | 1.00 | 0.99 to 1.01 | 1.000 |
| 1 | exp | 3 | 0.106 | 0.100 | 0.114 | 0.0004 | - | - | - | - |
| 1 | gather | 3 | 0.000 | 0.000 | 0.000 | 0.0000 | - | - | - | - |
| 1 | operand_plus_contract | 3 | 250.401 | 249.665 | 251.260 | 0.9950 | 12.583 | 1.00 | 0.99 to 1.01 | 1.000 |
| 1 | run_wall_from_log | 3 | 262.000 | 262.000 | 263.000 | - | - | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | outside_timed_region | 3 | 10.473 | 10.341 | 11.068 | - | - | - | - | - |
| 2 | total | 3 | 127.311 | 126.924 | 127.622 | 1.0000 | - | 1.98 | 1.97 to 1.99 | 0.988 |
| 2 | operand | 3 | 39.908 | 39.608 | 40.009 | 0.3135 | 4.011 | 2.03 | 1.95 to 2.05 | 1.016 |
| 2 | contract | 3 | 86.019 | 86.003 | 86.432 | 0.6757 | 8.645 | 1.98 | 1.95 to 2.01 | 0.989 |
| 2 | path | 3 | 1.180 | 1.175 | 1.184 | 0.0093 | - | 0.98 | 0.97 to 0.99 | 0.490 |
| 2 | exp | 3 | 0.115 | 0.106 | 0.117 | 0.0009 | - | - | - | - |
| 2 | gather | 3 | 1.708 | 0.000 | 1.946 | 0.0134 | - | - | - | - |
| 2 | operand_plus_contract | 3 | 126.012 | 125.627 | 126.340 | 0.9898 | 12.665 | 1.99 | 1.98 to 2.00 | 0.994 |
| 2 | run_wall_from_log | 3 | 137.000 | 137.000 | 138.000 | - | - | 1.91 | 1.90 to 1.92 | 0.956 |
| 2 | outside_timed_region | 3 | 9.689 | 9.378 | 11.076 | - | - | - | - | - |
| 4 | total | 3 | 66.754 | 65.782 | 67.576 | 1.0000 | - | 3.77 | 3.71 to 3.84 | 0.942 |
| 4 | operand | 3 | 20.808 | 20.340 | 21.773 | 0.3117 | 4.183 | 3.90 | 3.58 to 3.99 | 0.974 |
| 4 | contract | 3 | 44.428 | 44.115 | 44.581 | 0.6655 | 8.930 | 3.83 | 3.78 to 3.91 | 0.957 |
| 4 | path | 3 | 1.229 | 1.199 | 1.238 | 0.0184 | - | 0.94 | 0.93 to 0.97 | 0.235 |
| 4 | exp | 3 | 0.128 | 0.127 | 0.146 | 0.0019 | - | - | - | - |
| 4 | gather | 3 | 0.110 | 0.001 | 1.108 | 0.0016 | - | - | - | - |
| 4 | operand_plus_contract | 3 | 65.389 | 64.455 | 66.201 | 0.9796 | 13.144 | 3.83 | 3.77 to 3.90 | 0.957 |
| 4 | run_wall_from_log | 3 | 80.000 | 78.000 | 81.000 | - | - | 3.27 | 3.23 to 3.37 | 0.819 |
| 4 | outside_timed_region | 3 | 13.246 | 12.218 | 13.424 | - | - | - | - | - |

## Speed-up of the total against the number of GPUs, beside the timing noise

- q = 64, 2 GPUs: speed-up of the total 2.016, that is +0.8 percent against 2; the three 2-GPU totals differ by 1.4 percent and the three 1-GPU totals by 1.4 percent (largest over smallest); pairings of single repeats give 1.99 to 2.04, a range that contains 2.
- q = 64, 4 GPUs: speed-up of the total 4.019, that is +0.5 percent against 4; the three 4-GPU totals differ by 3.6 percent and the three 1-GPU totals by 1.4 percent (largest over smallest); pairings of single repeats give 3.94 to 4.14, a range that contains 4.
- q = 128, 2 GPUs: speed-up of the total 1.977, that is -1.2 percent against 2; the three 2-GPU totals differ by 0.5 percent and the three 1-GPU totals by 0.6 percent (largest over smallest); pairings of single repeats give 1.97 to 1.99, a range that does not contain 2.
- q = 128, 4 GPUs: speed-up of the total 3.770, that is -5.8 percent against 4; the three 4-GPU totals differ by 2.7 percent and the three 1-GPU totals by 0.6 percent (largest over smallest); pairings of single repeats give 3.71 to 3.84, a range that does not contain 4.

Runs with a wall time from the log: 18 of 18 (a run that was retried or cut by a preemption has none).
