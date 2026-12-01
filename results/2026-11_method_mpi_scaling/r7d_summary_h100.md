# R7d summary: state-vector and CPU baselines for one kernel entry (tag h100)

Node node2900, GPU NVIDIA H100 80GB HBM3, CPU Intel(R) Xeon(R) Platinum 8480+ (16 threads); qiskit 1.2.4, qiskit-aer 0.15.1, cupy 13.6.0, opt_einsum 3.4.0.

**Reading 0 (validity): holds.** Over 59 (q, pair) groups with at least two methods, the largest absolute difference of an entry to the median of the methods is 4.8e-15 (threshold 1e-09).

- **Reading 1 (their state-vector baseline, Aer on the CPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 47.3x, 334x, 5.09e+03x, 2.15e+04x; largest q run 30.
- **Reading 2 (Aer on the same GPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 34.2x, 92.2x, 965x, 3.44e+03x; largest q run 30.
- **Reading 3 (our own state-vector Gram on the GPU, the strongest baseline): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 26; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 0.0603x, 0.363x, 7.32x, 57x; largest q run 30.

**Reading 4 (largest q completed):** aer_cpu: q = 30; aer_gpu: q = 30; sv_cupy: q = 30; tn_cutn: q = 256; oe_gpu: q = 256; oe_cpu: q = 256.

**Reading 5 (their tensor-network baselines, cuTensorNet against):** opt_einsum on the CPU (numpy): crossover q* = 2, factor at the largest q both ran (q = 256) 32.6x, at q = 128: 15.9x; opt_einsum on the GPU (cupy, their released script): crossover q* = 2, factor at the largest q both ran (q = 256) 37x, at q = 128: 19.9x.

**Reading 6 (consistency with R7b): does not hold.** q = 16: 1.13 ms here against 5.00 ms printed by their unchanged script (0.23x); q = 32: 2.31 ms here against 8.00 ms printed by their unchanged script (0.29x).

Per-pair time (pair a, one kernel entry; seconds unless marked):

| q | cuTensorNet contraction, ms | cuTensorNet incl. path search, s | opt_einsum GPU, ms | opt_einsum CPU, ms | Aer CPU, s | Aer GPU, s | own state vector, one pair, s | own state vector, Gram per pair, ms |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.173 | 0.0312 | 1.18 | 0.479 | 0.0318 | 0.0502 | 0.000871 | 0.0518 |
| 4 | 0.298 | 0.054 | 2.53 | 1.08 | 0.0321 | 0.0324 | 0.00132 | 0.0483 |
| 8 | 0.575 | 0.0951 | 4.66 | 2.38 | 0.0343 | 0.034 | 0.00226 | 0.0492 |
| 12 | 0.852 | 0.135 | 7.08 | 3.78 | 0.0368 | 0.0369 | 0.00316 | 0.0571 |
| 16 | 1.13 | 0.175 | 9.66 | 5.46 | 0.0399 | 0.119 | 0.00732 | 0.0783 |
| 20 | 1.4 | 0.212 | 12.5 | 7.2 | 0.0663 | 0.0479 | 0.0125 | 0.0844 |
| 22 | 1.57 | 0.488 | 14.1 | 8.02 | 0.159 | 0.0736 | 0.00845 | 0.179 |
| 24 | 1.73 | 0.252 | 15.4 | 8.96 | 0.579 | 0.16 | 0.0109 | 0.629 |
| 26 | 1.89 | 0.27 | 16.6 | 9.88 | 2.39 | 0.502 | 0.0262 | 2.79 |
| 28 | 2.02 | 0.297 | 19.2 | 11.1 | 10.3 | 1.95 | 0.0653 | 14.8 |
| 29 | 2.1 | 0.302 | 19.1 | 11.6 | 21.9 | 3.72 | 0.114 | 41.1 |
| 30 | 2.17 | 0.315 | 23 | 12.2 | 46.5 | 7.46 | 0.213 | 124 |
| 32 | 2.31 | 0.334 | 22.6 | 13.5 | n/a | n/a | n/a | n/a |
| 33 | 2.38 | 0.341 | 23.3 | 14 | n/a | n/a | n/a | n/a |
| 52 | 3.69 | 0.535 | 41.7 | 27.4 | n/a | n/a | n/a | n/a |
| 102 | 7.14 | 1.08 | 118 | 92 | n/a | n/a | n/a | n/a |
| 128 | 8.94 | 1.39 | 178 | 142 | n/a | n/a | n/a | n/a |
| 192 | 13.4 | 2.31 | 366 | 314 | n/a | n/a | n/a | n/a |
| 256 | 17.8 | 3.22 | 658 | 581 | n/a | n/a | n/a | n/a |
