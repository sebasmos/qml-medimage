# R7c: their MPI scheme on A100, 1, 2 and 4 GPUs (synthetic data, one node per run)

| q | N (pairs) | GPUs | total s | contraction s | speed-up | efficiency | largest difference to the 1-GPU kernel | host |
|---|---|---|---|---|---|---|---|---|
| 128 | 200 (19,900) | 1 | 338.0 | 243.6 | 1.00x | 1.000 | - | node1927 (NVIDIA A100-SXM4-80GB) |
| 128 | 200 (19,900) | 2 | 176.9 | 122.9 | 1.91x | 0.955 | 0.0e+00 | node3903 (NVIDIA A100 80GB PCIe) |
| 128 | 200 | 4 | not run | | | | | |

## Reading, by the rule fixed beforehand

**Their multi-GPU claim is not decided (a required run is missing) on A100** (rule: speed-up of at least 3.6 on 4 GPUs and kernels equal to the 1-GPU kernel, in every configuration). No 4-GPU run exists. See the table for the kernel differences and the runs that are missing. Share of off-diagonal entries of at least 1e-3 in the 1-GPU kernel: q = 128, N = 200: 0.000. Where this share is below 0.5 the equality of the rounded kernels compares (nearly) identity matrices and is uninformative (at 128 qubits every off-diagonal entry of these synthetic data rounds to zero at 8 decimals; finding of the independent review of 4 Nov).
