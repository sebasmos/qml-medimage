# R7c: their MPI scheme on H100, 1, 2 and 4 GPUs (synthetic data, one node per run)

| q | N (pairs) | GPUs | total s | contraction s | speed-up | efficiency | largest difference to the 1-GPU kernel | host |
|---|---|---|---|---|---|---|---|---|
| 64 | 400 (79,800) | 1 | 607.7 | 408.9 | 1.00x | 1.000 | - | node3209 (NVIDIA H100 80GB HBM3) |
| 64 | 400 (79,800) | 2 | 255.3 | 175.2 | 2.38x | 1.190 | 0.0e+00 | node2906 (NVIDIA H100 80GB HBM3) |
| 64 | 400 (79,800) | 4 | 208.3 | 134.7 | 2.92x | 0.729 | 0.0e+00 | node2901 (NVIDIA H100 80GB HBM3) |
| 128 | 200 (19,900) | 1 | 260.4 | 179.0 | 1.00x | 1.000 | - | node4508 (NVIDIA H100 NVL) |
| 128 | 200 (19,900) | 2 | 131.5 | 91.2 | 1.98x | 0.990 | 0.0e+00 | node2906 (NVIDIA H100 80GB HBM3) |
| 128 | 200 (19,900) | 4 | 105.7 | 69.4 | 2.46x | 0.616 | 0.0e+00 | node2901 (NVIDIA H100 80GB HBM3) |

## Reading, by the rule fixed beforehand

**Their multi-GPU claim is not replicated on H100** (rule: speed-up of at least 3.6 on 4 GPUs and kernels equal to the 1-GPU kernel, in every configuration). Speed-up at 4 GPUs: 2.92x (efficiency 0.729) at q = 64, N = 400, 2.46x (efficiency 0.616) at q = 128, N = 200. See the table for the kernel differences and the runs that are missing. Share of off-diagonal entries of at least 1e-3 in the 1-GPU kernel: q = 64, N = 400: 0.000, q = 128, N = 200: 0.000. Where this share is below 0.5 the equality of the rounded kernels compares (nearly) identity matrices and is uninformative (at 128 qubits every off-diagonal entry of these synthetic data rounds to zero at 8 decimals; finding of the independent review of 4 Nov).
