# Stage breakdown of the same-node series on L40S, node node4503

Descriptive. Written by `timing_breakdown.py` from `out/node4503/results.jsonl` and the worker log; the docstring of the script says what each column is. The decision rule of the series reads the row `total` only.

## q = 64, N = 400

| GPUs | phase | runs | median s | smallest s | largest s | share of the median total | ms per pair | speed-up | range over pairings of repeats | efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | total | 3 | 1131.522 | 1129.753 | 1131.547 | 1.0000 | - | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | operand | 3 | 194.290 | 192.791 | 195.413 | 0.1717 | 2.435 | 1.00 | 0.99 to 1.01 | 1.000 |
| 1 | contract | 3 | 936.157 | 935.305 | 936.408 | 0.8273 | 11.731 | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | path | 3 | 0.689 | 0.689 | 0.708 | 0.0006 | - | 1.00 | 0.97 to 1.03 | 1.000 |
| 1 | exp | 3 | 0.113 | 0.108 | 0.131 | 0.0001 | - | - | - | - |
| 1 | gather | 3 | 0.004 | 0.003 | 0.012 | 0.0000 | - | - | - | - |
| 1 | operand_plus_contract | 3 | 1130.698 | 1128.948 | 1130.718 | 0.9993 | 14.169 | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | run_wall_from_log | 3 | 1146.000 | 1145.000 | 1148.000 | - | - | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | outside_timed_region | 3 | 15.247 | 14.478 | 16.453 | - | - | - | - | - |
| 2 | total | 3 | 571.635 | 571.630 | 573.964 | 1.0000 | - | 1.98 | 1.97 to 1.98 | 0.990 |
| 2 | operand | 3 | 104.827 | 104.809 | 106.796 | 0.1834 | 2.627 | 1.85 | 1.81 to 1.86 | 0.927 |
| 2 | contract | 3 | 465.943 | 465.810 | 466.251 | 0.8151 | 11.678 | 2.01 | 2.01 to 2.01 | 1.005 |
| 2 | path | 3 | 0.783 | 0.742 | 0.866 | 0.0014 | - | 0.88 | 0.80 to 0.95 | 0.440 |
| 2 | exp | 3 | 0.131 | 0.129 | 0.133 | 0.0002 | - | - | - | - |
| 2 | gather | 3 | 1.392 | 1.293 | 2.400 | 0.0024 | - | - | - | - |
| 2 | operand_plus_contract | 3 | 570.752 | 570.637 | 573.047 | 0.9985 | 14.305 | 1.98 | 1.97 to 1.98 | 0.991 |
| 2 | run_wall_from_log | 3 | 584.000 | 584.000 | 586.000 | - | - | 1.96 | 1.95 to 1.97 | 0.981 |
| 2 | outside_timed_region | 3 | 12.365 | 12.036 | 12.370 | - | - | - | - | - |
| 4 | total | 3 | 287.684 | 286.179 | 287.733 | 1.0000 | - | 3.93 | 3.93 to 3.95 | 0.983 |
| 4 | operand | 3 | 53.419 | 52.391 | 53.451 | 0.1857 | 2.678 | 3.64 | 3.61 to 3.73 | 0.909 |
| 4 | contract | 3 | 233.160 | 232.872 | 233.267 | 0.8105 | 11.687 | 4.02 | 4.01 to 4.02 | 1.004 |
| 4 | path | 3 | 0.904 | 0.763 | 0.911 | 0.0031 | - | 0.76 | 0.76 to 0.93 | 0.191 |
| 4 | exp | 3 | 0.152 | 0.142 | 0.161 | 0.0005 | - | - | - | - |
| 4 | gather | 3 | 0.727 | 0.686 | 1.010 | 0.0025 | - | - | - | - |
| 4 | operand_plus_contract | 3 | 286.611 | 285.263 | 286.686 | 0.9963 | 14.366 | 3.95 | 3.94 to 3.96 | 0.986 |
| 4 | run_wall_from_log | 3 | 299.000 | 298.000 | 299.000 | - | - | 3.83 | 3.83 to 3.85 | 0.958 |
| 4 | outside_timed_region | 3 | 11.316 | 11.267 | 11.821 | - | - | - | - | - |

## q = 128, N = 200

| GPUs | phase | runs | median s | smallest s | largest s | share of the median total | ms per pair | speed-up | range over pairings of repeats | efficiency |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | total | 3 | 566.813 | 566.471 | 569.028 | 1.0000 | - | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | operand | 3 | 95.580 | 94.560 | 96.735 | 0.1686 | 4.803 | 1.00 | 0.98 to 1.02 | 1.000 |
| 1 | contract | 3 | 470.543 | 469.790 | 470.648 | 0.8302 | 23.645 | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | path | 3 | 1.280 | 1.225 | 1.489 | 0.0023 | - | 1.00 | 0.82 to 1.22 | 1.000 |
| 1 | exp | 3 | 0.155 | 0.142 | 0.162 | 0.0003 | - | - | - | - |
| 1 | gather | 3 | 0.001 | 0.001 | 0.001 | 0.0000 | - | - | - | - |
| 1 | operand_plus_contract | 3 | 565.370 | 565.103 | 567.383 | 0.9975 | 28.411 | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | run_wall_from_log | 3 | 576.000 | 576.000 | 578.000 | - | - | 1.00 | 1.00 to 1.00 | 1.000 |
| 1 | outside_timed_region | 3 | 9.187 | 8.972 | 9.529 | - | - | - | - | - |
| 2 | total | 3 | 287.728 | 287.657 | 288.288 | 1.0000 | - | 1.97 | 1.96 to 1.98 | 0.985 |
| 2 | operand | 3 | 50.509 | 49.533 | 50.729 | 0.1755 | 5.076 | 1.89 | 1.86 to 1.95 | 0.946 |
| 2 | contract | 3 | 236.005 | 235.488 | 236.606 | 0.8202 | 23.719 | 1.99 | 1.99 to 2.00 | 0.997 |
| 2 | path | 3 | 1.347 | 1.347 | 1.636 | 0.0047 | - | 0.95 | 0.75 to 1.11 | 0.475 |
| 2 | exp | 3 | 0.164 | 0.137 | 0.171 | 0.0006 | - | - | - | - |
| 2 | gather | 3 | 0.426 | 0.001 | 1.257 | 0.0015 | - | - | - | - |
| 2 | operand_plus_contract | 3 | 286.217 | 286.139 | 286.514 | 0.9947 | 28.766 | 1.98 | 1.97 to 1.98 | 0.988 |
| 2 | run_wall_from_log | 3 | 297.000 | 296.000 | 297.000 | - | - | 1.94 | 1.94 to 1.95 | 0.970 |
| 2 | outside_timed_region | 3 | 8.712 | 8.272 | 9.343 | - | - | - | - | - |
| 4 | total | 3 | 146.849 | 145.857 | 146.968 | 1.0000 | - | 3.86 | 3.85 to 3.90 | 0.965 |
| 4 | operand | 3 | 26.693 | 26.075 | 26.736 | 0.1818 | 5.365 | 3.58 | 3.54 to 3.71 | 0.895 |
| 4 | contract | 3 | 118.468 | 117.991 | 118.646 | 0.8067 | 23.813 | 3.97 | 3.96 to 3.99 | 0.993 |
| 4 | path | 3 | 1.613 | 1.301 | 1.640 | 0.0110 | - | 0.79 | 0.75 to 1.14 | 0.198 |
| 4 | exp | 3 | 0.166 | 0.165 | 0.177 | 0.0011 | - | - | - | - |
| 4 | gather | 3 | 0.633 | 0.496 | 0.653 | 0.0043 | - | - | - | - |
| 4 | operand_plus_contract | 3 | 145.161 | 144.066 | 145.382 | 0.9885 | 29.178 | 3.89 | 3.89 to 3.94 | 0.974 |
| 4 | run_wall_from_log | 3 | 156.000 | 155.000 | 156.000 | - | - | 3.69 | 3.69 to 3.73 | 0.923 |
| 4 | outside_timed_region | 3 | 9.143 | 9.032 | 9.151 | - | - | - | - | - |

## Speed-up of the total against the number of GPUs, beside the timing noise

- q = 64, 2 GPUs: speed-up of the total 1.979, that is -1.0 percent against 2; the three 2-GPU totals differ by 0.4 percent and the three 1-GPU totals by 0.2 percent (largest over smallest); pairings of single repeats give 1.97 to 1.98, a range that does not contain 2.
- q = 64, 4 GPUs: speed-up of the total 3.933, that is -1.7 percent against 4; the three 4-GPU totals differ by 0.5 percent and the three 1-GPU totals by 0.2 percent (largest over smallest); pairings of single repeats give 3.93 to 3.95, a range that does not contain 4.
- q = 128, 2 GPUs: speed-up of the total 1.970, that is -1.5 percent against 2; the three 2-GPU totals differ by 0.2 percent and the three 1-GPU totals by 0.5 percent (largest over smallest); pairings of single repeats give 1.96 to 1.98, a range that does not contain 2.
- q = 128, 4 GPUs: speed-up of the total 3.860, that is -3.5 percent against 4; the three 4-GPU totals differ by 0.8 percent and the three 1-GPU totals by 0.5 percent (largest over smallest); pairings of single repeats give 3.85 to 3.90, a range that does not contain 4.

Runs with a wall time from the log: 18 of 18 (a run that was retried or cut by a preemption has none).
