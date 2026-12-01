# R7 multi-GPU scaling (their per-rank scheme, synthetic data, L40S, kernel max difference to 1 GPU = 0.0)

| q | N (pairs) | GPUs | total s | speed-up | efficiency | job |
|---|---|---|---|---|---|---|
| 64 | 400 (79,800) | 1 | 1099.9 | 1.00 | 1.00 | 27529375 |
| 64 | 400 | 2 | 547.7 | 2.01 | 1.00 | 27529443 |
| 64 | 400 | 4 | 274.5 | 4.01 | 1.00 | 27529444 |
| 128 | 200 (19,900) | 1 | 542.3 | 1.00 | 1.00 | 27531212 |
| 128 | 200 | 2 | 275.0 | 1.97 | 0.99 | 27531280 |
| 128 | 200 | 4 | 139.0 | 3.90 | 0.98 | 27531281 |

Six GPUs (3 Nov, no single job can hold six under the per-user limits, so a six-way split run as six one-GPU jobs; their pair-splitting scheme has no communication before the final gather): q = 64, N = 400: slowest rank 184.6 s, MPI-equivalent total 185.1 s, 5.94x, efficiency 0.991; q = 128, N = 200: slowest rank 92.5 s, MPI-equivalent total 92.7 s, 5.85x, efficiency 0.975; both kernels identical to the 1-GPU kernel (largest difference 0.0). A four-way split at q = 128 (139.1 s, 3.90x) reproduces the MPI 4-GPU run (139.0 s). Near-linear scaling reproduces to 4 GPUs as MPI and to 6 GPUs as a split; see README.md.

**Note added 4 Nov 2026 (independent review):** where this file says the kernels are identical, at 128 qubits these synthetic kernels are identity matrices (every off-diagonal entry rounds to zero at 8 decimals) and at 64 qubits only 175 of 79,800 off-diagonal entries are non-zero, so the equality is weak evidence; the unrounded amplitudes of the four-way and six-way splits are identical, and README.md section R7e has a check with non-zero entries.
