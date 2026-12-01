# L55 summary: fully learned multiple-kernel weights (reading of RUNBOOK row L55)

Runs: 160 of 160. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

Validity (unchanged columns against parts_b, amended rule): mean absolute AUC difference 5.5e-05, largest 0.0028 over 800 entries (valid).

**Reading: no learned-weight gain.** Mean share of the learned weight on quantum members of HB (weights above 0.02 listed in the stored detail): 0.678.

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| HB_mkl minus C7t_mkl | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0012 | [-0.0034, +0.0009] | tied |
| HB_mkl minus C7t_mkl | medsiglip-448-v2 | q64 | 20 | +0.0009 | [-0.0017, +0.0036] | tied |
| HB_mkl minus C7t_mkl | rad-dino | small(4,8,12) | 20 | +0.0036 | [+0.0005, +0.0066] | tied |
| HB_mkl minus C7t_mkl | rad-dino | q64 | 20 | -0.0006 | [-0.0031, +0.0019] | tied |
| HB_mkl minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0075 | [-0.0130, -0.0019] | behind |
| HB_mkl minus rbf_cv | medsiglip-448-v2 | q64 | 20 | +0.0019 | [-0.0023, +0.0062] | tied |
| HB_mkl minus rbf_cv | rad-dino | small(4,8,12) | 20 | -0.0007 | [-0.0032, +0.0017] | tied |
| HB_mkl minus rbf_cv | rad-dino | q64 | 20 | +0.0013 | [-0.0017, +0.0043] | tied |
| H7_mkl minus C7_mkl | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0044 | [-0.0069, -0.0020] | behind |
| H7_mkl minus C7_mkl | medsiglip-448-v2 | q64 | 20 | +0.0002 | [-0.0038, +0.0042] | tied |
| H7_mkl minus C7_mkl | rad-dino | small(4,8,12) | 20 | +0.0025 | [+0.0002, +0.0049] | tied |
| H7_mkl minus C7_mkl | rad-dino | q64 | 20 | +0.0005 | [-0.0018, +0.0027] | tied |
| C7t_mkl minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0062 | [-0.0110, -0.0015] | tied |
| C7t_mkl minus rbf_cv | medsiglip-448-v2 | q64 | 20 | +0.0010 | [-0.0018, +0.0038] | tied |
| C7t_mkl minus rbf_cv | rad-dino | small(4,8,12) | 20 | -0.0043 | [-0.0080, -0.0006] | tied |
| C7t_mkl minus rbf_cv | rad-dino | q64 | 20 | +0.0018 | [+0.0000, +0.0036] | tied |
| HB_mkl minus HB_alignf(NNLS, parts_b) | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0019 | [+0.0007, +0.0032] | tied |
| HB_mkl minus HB_alignf(NNLS, parts_b) | medsiglip-448-v2 | q64 | 20 | +0.0002 | [-0.0012, +0.0016] | tied |
| HB_mkl minus HB_alignf(NNLS, parts_b) | rad-dino | small(4,8,12) | 20 | +0.0005 | [-0.0007, +0.0017] | tied |
| HB_mkl minus HB_alignf(NNLS, parts_b) | rad-dino | q64 | 20 | +0.0000 | [-0.0018, +0.0019] | tied |
