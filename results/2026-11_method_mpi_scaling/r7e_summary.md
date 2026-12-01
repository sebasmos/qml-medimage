# R7e summary: partitioning of their MPI scheme with non-trivial kernel entries (q = 128, N = 60, angles in [-0.05, 0.05], L40S)

| GPUs | host | total s | share of off-diagonal entries >= 1e-3 | largest difference of the rounded kernel to 1 GPU | largest difference of the unrounded amplitudes to 1 GPU |
|---|---|---|---|---|---|
| 1 | node4203 (NVIDIA L40S) | 50.3 | 1.000 | - | - |
| 2 | node4203 (NVIDIA L40S) | 25.7 | 1.000 | 0.0e+00 | 0.0e+00 |
| 4 | node3408 (NVIDIA L40S) | 15.0 | 1.000 | 0.0e+00 | 0.0e+00 |

**Reading: the partitioning with non-trivial entries is VERIFIED.** Rule: (a) at least 50 percent of the off-diagonal entries of the 1-GPU kernel at least 1e-3, (b) rounded kernels on 2 and 4 GPUs equal to the 1-GPU kernel exactly, (c) unrounded amplitudes within 1e-13.
