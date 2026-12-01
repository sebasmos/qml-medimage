# R7c: their MPI scheme on H200, 1, 2 and 4 GPUs (synthetic data, one node per run)

| q | N (pairs) | GPUs | total s | contraction s | speed-up | efficiency | largest difference to the 1-GPU kernel | host |
|---|---|---|---|---|---|---|---|---|
| 64 | 400 (79,800) | 1 | 494.5 | 333.1 | 1.00x | 1.000 | - | node4400 (NVIDIA H200) |
| 64 | 400 (79,800) | 2 | 245.9 | 163.5 | 2.01x | 1.006 | 0.0e+00 | node2434 (NVIDIA H200) |
| 64 | 400 (79,800) | 4 | 193.3 | 120.3 | 2.56x | 0.640 | 0.0e+00 | node4801 (NVIDIA H200) |
| 128 | 200 (19,900) | 1 | 301.6 | 198.5 | 1.00x | 1.000 | - | node4500 (NVIDIA H200) |
| 128 | 200 (19,900) | 2 | 125.9 | 84.3 | 2.40x | 1.198 | 0.0e+00 | node2434 (NVIDIA H200) |
| 128 | 200 (19,900) | 4 | 66.3 | 43.7 | 4.55x | 1.137 | 0.0e+00 | node4300 (NVIDIA H200) |

## Reading, by the rule fixed beforehand

**Their multi-GPU claim is not replicated on H200** (rule: speed-up of at least 3.6 on 4 GPUs and kernels equal to the 1-GPU kernel, in every configuration). Speed-up at 4 GPUs: 2.56x (efficiency 0.640) at q = 64, N = 400, 4.55x (efficiency 1.137) at q = 128, N = 200. See the table for the kernel differences and the runs that are missing. Share of off-diagonal entries of at least 1e-3 in the 1-GPU kernel: q = 64, N = 400: 0.000, q = 128, N = 200: 0.000. Where this share is below 0.5 the equality of the rounded kernels compares (nearly) identity matrices and is uninformative (at 128 qubits every off-diagonal entry of these synthetic data rounds to zero at 8 decimals; finding of the independent review of 4 Nov).
