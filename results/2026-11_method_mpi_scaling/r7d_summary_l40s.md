# R7d summary: state-vector and CPU baselines for one kernel entry (tag l40s)

Node node4206, GPU NVIDIA L40S, CPU INTEL(R) XEON(R) PLATINUM 8562Y+ (16 threads); qiskit 1.2.4, qiskit-aer 0.15.1, cupy 13.6.0, opt_einsum 3.4.0.

**Reading 0 (validity): holds.** Over 59 (q, pair) groups with at least two methods, the largest absolute difference of an entry to the median of the methods is 4.8e-15 (threshold 1e-09).

- **Reading 1 (their state-vector baseline, Aer on the CPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 10.7x, 62.5x, 945x, 3.46e+03x; largest q run 30.
- **Reading 2 (Aer on the same GPU): a 10-fold speed-up of the GPU tensor network holds at q = 30.** Crossover q* = 2; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 9.42x, 32x, 471x, 3.03e+03x; largest q run 30.
- **Reading 3 (our own state-vector Gram on the GPU, the strongest baseline): a 10-fold speed-up of the GPU tensor network holds at q = 29 (the largest q this method reached; it did not reach 30).** Crossover q* = 25; speed-up factor (method time / tensor-network time) at q = 20, 24, 28, 30: 0.0141x, 0.598x, 16.9x, n/a; largest q run 29.

**Reading 4 (largest q completed):** aer_cpu: q = 30; aer_gpu: q = 30; sv_cupy: q = 29 (next failure: OutOfMemoryError: Out of memory allocating 17,179,869,184 bytes (allocated so far: 34,359,); tn_cutn: q = 256; oe_gpu: q = 256; oe_cpu: q = 256.

**Reading 5 (their tensor-network baselines, cuTensorNet against):** opt_einsum on the CPU (numpy): crossover q* = 2, factor at the largest q both ran (q = 256) 9.53x, at q = 128: 4.65x; opt_einsum on the GPU (cupy, their released script): crossover q* = 2, factor at the largest q both ran (q = 256) 10.5x, at q = 128: 5.77x.

**Reading 6 (consistency with R7b): holds.** q = 16: 2.88 ms here against 4.00 ms printed by their unchanged script (0.72x); q = 32: 5.77 ms here against 7.00 ms printed by their unchanged script (0.82x).

Per-pair time (pair a, one kernel entry; seconds unless marked):

| q | cuTensorNet contraction, ms | cuTensorNet incl. path search, s | opt_einsum GPU, ms | opt_einsum CPU, ms | Aer CPU, s | Aer GPU, s | own state vector, one pair, s | own state vector, Gram per pair, ms |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.354 | 0.0268 | 0.853 | 0.361 | 0.0227 | 0.0227 | 0.000665 | 0.0396 |
| 4 | 0.704 | 0.0409 | 1.86 | 0.798 | 0.0228 | 0.0234 | 0.000955 | 0.0359 |
| 8 | 1.43 | 0.0728 | 3.43 | 1.75 | 0.0244 | 0.0245 | 0.00163 | 0.0376 |
| 12 | 2.15 | 0.105 | 5.21 | 2.84 | 0.0257 | 0.0261 | 0.00227 | 0.0392 |
| 16 | 2.88 | 0.136 | 7.1 | 4.07 | 0.0275 | 0.0941 | 0.00311 | 0.0401 |
| 20 | 3.6 | 0.166 | 9.38 | 5.28 | 0.0385 | 0.0339 | 0.00465 | 0.0506 |
| 22 | 3.98 | 0.184 | 10.5 | 6.05 | 0.0785 | 0.0562 | 0.00706 | 0.511 |
| 24 | 4.33 | 0.198 | 11.4 | 6.77 | 0.271 | 0.139 | 0.0279 | 2.59 |
| 26 | 4.7 | 0.214 | 12.4 | 7.4 | 1.12 | 0.456 | 0.0794 | 11.6 |
| 28 | 5.06 | 0.23 | 13.7 | 8.29 | 4.78 | 2.38 | 0.461 | 85.7 |
| 29 | 5.24 | 0.24 | 14.4 | 8.81 | 9.85 | 6.65 | 0.501 | 183 |
| 30 | 5.41 | 0.25 | 15.1 | 9.26 | 18.7 | 16.4 | n/a | n/a |
| 32 | 5.77 | 0.26 | 16.3 | 9.85 | n/a | n/a | n/a | n/a |
| 33 | 5.95 | 0.266 | 17 | 10.5 | n/a | n/a | n/a | n/a |
| 52 | 9.38 | 0.417 | 30.3 | 20.2 | n/a | n/a | n/a | n/a |
| 102 | 18.4 | 0.842 | 88.1 | 68.5 | n/a | n/a | n/a | n/a |
| 128 | 23.1 | 1.14 | 133 | 108 | n/a | n/a | n/a | n/a |
| 192 | 34.6 | 1.71 | 265 | 228 | n/a | n/a | n/a | n/a |
| 256 | 46.2 | 2.39 | 485 | 440 | n/a | n/a | n/a | n/a |
