# R7d summary: state-vector and CPU baselines for one kernel entry (tag h200)

Node node3001, GPU NVIDIA H200, CPU INTEL(R) XEON(R) PLATINUM 8580 (16 threads); qiskit 1.2.4, qiskit-aer 0.15.1, cupy 13.6.0, opt_einsum 3.4.0.

**Reading 0 (validity): holds.** Over 59 (q, pair) groups with at least two methods, the largest absolute difference of an entry to the median of the methods is 4.8e-15 (threshold 1e-09).

- **Reading 1 (their state-vector baseline, Aer on the CPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 31x, 167x, 2.51e+03x, 9.52e+03x; largest q run 30.
- **Reading 2 (Aer on the same GPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 28.9x, 160x, 2.76e+03x, 1.06e+04x; largest q run 30.
- **Reading 3 (our own state-vector Gram on the GPU, the strongest baseline): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 26; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 0.0389x, 0.29x, 30x, 166x; largest q run 30.

**Reading 4 (largest q completed):** aer_cpu: q = 30; aer_gpu: q = 30; sv_cupy: q = 30; tn_cutn: q = 256; oe_gpu: q = 256; oe_cpu: q = 256.

**Reading 5 (their tensor-network baselines, cuTensorNet against):** opt_einsum on the CPU (numpy): crossover q* = 2, factor at the largest q both ran (q = 256) 28.1x, at q = 128: 13.5x; opt_einsum on the GPU (cupy, their released script): crossover q* = 2, factor at the largest q both ran (q = 256) 29.9x, at q = 128: 16.6x.

**Reading 6 (consistency with R7b): does not hold.** q = 16: 1.03 ms here against 3.00 ms printed by their unchanged script (0.34x); q = 32: 2.06 ms here against 5.00 ms printed by their unchanged script (0.41x).

Per-pair time (pair a, one kernel entry; seconds unless marked):

| q | cuTensorNet contraction, ms | cuTensorNet incl. path search, s | opt_einsum GPU, ms | opt_einsum CPU, ms | Aer CPU, s | Aer GPU, s | own state vector, one pair, s | own state vector, Gram per pair, ms |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.148 | 0.0243 | 0.903 | 0.349 | 0.0234 | 0.0235 | 0.000692 | 0.0446 |
| 4 | 0.268 | 0.0406 | 1.91 | 0.829 | 0.0239 | 0.0243 | 0.000989 | 0.038 |
| 8 | 0.528 | 0.0724 | 3.51 | 1.82 | 0.0255 | 0.0255 | 0.00164 | 0.0386 |
| 12 | 0.772 | 0.104 | 5.33 | 2.86 | 0.0266 | 0.0269 | 0.00234 | 0.0433 |
| 16 | 1.03 | 0.134 | 7.31 | 4.06 | 0.0285 | 0.0291 | 0.00347 | 0.0434 |
| 20 | 1.29 | 0.164 | 9.45 | 5.42 | 0.0399 | 0.0371 | 0.00517 | 0.0501 |
| 22 | 1.42 | 0.179 | 10.5 | 6.06 | 0.0805 | 0.0571 | 0.00628 | 0.132 |
| 24 | 1.56 | 0.199 | 11.6 | 6.87 | 0.26 | 0.249 | 0.00811 | 0.452 |
| 26 | 1.69 | 0.211 | 13.1 | 7.61 | 1.07 | 1.21 | 0.0236 | 2.09 |
| 28 | 1.8 | 0.228 | 14.2 | 8.58 | 4.53 | 4.97 | 0.44 | 54.1 |
| 29 | 1.87 | 0.235 | 14.7 | 8.96 | 9.28 | 10.1 | 0.231 | 66.5 |
| 30 | 1.96 | 0.25 | 15.4 | 9.46 | 18.6 | 20.8 | 0.628 | 326 |
| 32 | 2.06 | 0.255 | 16.6 | 10.3 | n/a | n/a | n/a | n/a |
| 33 | 2.11 | 0.26 | 17.1 | 10.7 | n/a | n/a | n/a | n/a |
| 52 | 3.31 | 0.409 | 31.3 | 21.1 | n/a | n/a | n/a | n/a |
| 102 | 6.47 | 0.827 | 87.4 | 70.6 | n/a | n/a | n/a | n/a |
| 128 | 8.1 | 1.06 | 134 | 110 | n/a | n/a | n/a | n/a |
| 192 | 12.2 | 1.68 | 270 | 244 | n/a | n/a | n/a | n/a |
| 256 | 16.2 | 2.41 | 483 | 454 | n/a | n/a | n/a | n/a |
