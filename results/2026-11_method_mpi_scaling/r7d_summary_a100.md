# R7d summary: state-vector and CPU baselines for one kernel entry (tag a100)

Node node3902, GPU NVIDIA A100 80GB PCIe, CPU Intel(R) Xeon(R) Platinum 8368 CPU @ 2.40GHz (16 threads); qiskit 1.2.4, qiskit-aer 0.15.1, cupy 13.6.0, opt_einsum 3.4.0.

**Reading 0 (validity): holds.** Over 59 (q, pair) groups with at least two methods, the largest absolute difference of an entry to the median of the methods is 4.8e-15 (threshold 1e-09).

- **Reading 1 (their state-vector baseline, Aer on the CPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 41.1x, 318x, 4.86e+03x, 1.32e+04x; largest q run 30.
- **Reading 2 (Aer on the same GPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 25.4x, 142x, 1.65e+03x, 2.9e+03x; largest q run 30.
- **Reading 3 (our own state-vector Gram on the GPU, the strongest baseline): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 25; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 0.0481x, 0.564x, 19.1x, 191x; largest q run 30.

**Reading 4 (largest q completed):** aer_cpu: q = 30; aer_gpu: q = 30; sv_cupy: q = 30; tn_cutn: q = 256; oe_gpu: q = 256; oe_cpu: q = 256.

**Reading 5 (their tensor-network baselines, cuTensorNet against):** opt_einsum on the CPU (numpy): crossover q* = 2, factor at the largest q both ran (q = 256) 23.2x, at q = 128: 11.4x; opt_einsum on the GPU (cupy, their released script): crossover q* = 2, factor at the largest q both ran (q = 256) 27.1x, at q = 128: 15.2x.

**Reading 6 (consistency with R7b): does not hold.** q = 16: 1.50 ms here against 6.00 ms printed by their unchanged script (0.25x); q = 32: 2.99 ms here against 7.00 ms printed by their unchanged script (0.43x).

Per-pair time (pair a, one kernel entry; seconds unless marked):

| q | cuTensorNet contraction, ms | cuTensorNet incl. path search, s | opt_einsum GPU, ms | opt_einsum CPU, ms | Aer CPU, s | Aer GPU, s | own state vector, one pair, s | own state vector, Gram per pair, ms |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.215 | 0.0307 | 1.41 | 0.509 | 0.0325 | 0.0327 | 0.00141 | 0.0663 |
| 4 | 0.385 | 0.0567 | 3.01 | 1.17 | 0.0329 | 0.0335 | 0.00208 | 0.065 |
| 8 | 0.757 | 0.0979 | 5.69 | 2.56 | 0.0355 | 0.0355 | 0.00342 | 0.0674 |
| 12 | 1.12 | 0.138 | 8.47 | 3.99 | 0.0377 | 0.0382 | 0.00485 | 0.0718 |
| 16 | 1.5 | 0.188 | 12.2 | 5.55 | 0.0418 | 0.0406 | 0.00637 | 0.0693 |
| 20 | 1.85 | 0.224 | 14.8 | 7.41 | 0.0761 | 0.047 | 0.0102 | 0.0891 |
| 22 | 2.07 | 0.242 | 16.5 | 8.44 | 0.194 | 0.114 | 0.0154 | 0.303 |
| 24 | 2.25 | 0.273 | 18.3 | 9.3 | 0.715 | 0.319 | 0.0434 | 1.27 |
| 26 | 2.43 | 0.285 | 20.7 | 10.4 | 3 | 1.14 | 0.0974 | 6.47 |
| 28 | 2.64 | 0.331 | 23.1 | 11.9 | 12.8 | 4.34 | 0.331 | 50.4 |
| 29 | 2.72 | 0.305 | 22.2 | 11.7 | 16.2 | 3.99 | 0.419 | 128 |
| 30 | 2.8 | 0.317 | 23.1 | 12.3 | 37 | 8.14 | 1.01 | 536 |
| 32 | 2.99 | 0.331 | 24.9 | 13.3 | n/a | n/a | n/a | n/a |
| 33 | 3.08 | 0.338 | 25.6 | 13.8 | n/a | n/a | n/a | n/a |
| 52 | 4.83 | 0.531 | 46 | 27.1 | n/a | n/a | n/a | n/a |
| 102 | 9.44 | 1.15 | 124 | 86.7 | n/a | n/a | n/a | n/a |
| 128 | 11.8 | 1.37 | 180 | 135 | n/a | n/a | n/a | n/a |
| 192 | 17.8 | 2.17 | 368 | 296 | n/a | n/a | n/a | n/a |
| 256 | 23.7 | 3.05 | 641 | 548 | n/a | n/a | n/a | n/a |
