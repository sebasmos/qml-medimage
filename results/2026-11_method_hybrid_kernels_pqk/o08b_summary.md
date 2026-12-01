# O08b summary: richer projected-kernel observables at q = 64 and 128 (reading of RUNBOOK row O08b)

Runs: 80 of 80. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: no effect.** Control: the one-qubit kernel of this driver against the stored `pqk_cv` of the same runs, mean absolute AUC difference 1.3e-05 over 80 runs.

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| pqk3_cv minus pqk1_cv | medsiglip-448-v2 | q64 | 20 | +0.0004 | [-0.0021, +0.0029] | tied |
| pqk3_cv minus pqk1_cv | medsiglip-448-v2 | q128 | 20 | -0.0022 | [-0.0049, +0.0005] | tied |
| pqk3_cv minus pqk1_cv | rad-dino | q64 | 20 | -0.0000 | [-0.0028, +0.0028] | tied |
| pqk3_cv minus pqk1_cv | rad-dino | q128 | 20 | -0.0004 | [-0.0035, +0.0027] | tied |
| pqkR_cv minus pqk1_cv | medsiglip-448-v2 | q64 | 20 | -0.0270 | [-0.0388, -0.0153] | behind |
| pqkR_cv minus pqk1_cv | medsiglip-448-v2 | q128 | 20 | -0.0633 | [-0.0872, -0.0394] | behind |
| pqkR_cv minus pqk1_cv | rad-dino | q64 | 20 | -0.0355 | [-0.0449, -0.0261] | behind |
| pqkR_cv minus pqk1_cv | rad-dino | q128 | 20 | -0.0587 | [-0.0761, -0.0413] | behind |
| pqk3_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | +0.0003 | [-0.0014, +0.0019] | tied |
| pqk3_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | -0.0026 | [-0.0050, -0.0002] | tied |
| pqk3_cv minus rbf_cv | rad-dino | q64 | 20 | +0.0001 | [-0.0023, +0.0024] | tied |
| pqk3_cv minus rbf_cv | rad-dino | q128 | 20 | +0.0005 | [-0.0011, +0.0020] | tied |
| pqkR_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | -0.0271 | [-0.0388, -0.0154] | behind |
| pqkR_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | -0.0637 | [-0.0878, -0.0396] | behind |
| pqkR_cv minus rbf_cv | rad-dino | q64 | 20 | -0.0354 | [-0.0451, -0.0257] | behind |
| pqkR_cv minus rbf_cv | rad-dino | q128 | 20 | -0.0578 | [-0.0759, -0.0397] | behind |
| pqk1_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | -0.0001 | [-0.0024, +0.0022] | tied |
| pqk1_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | -0.0004 | [-0.0041, +0.0034] | tied |
| pqk1_cv minus rbf_cv | rad-dino | q64 | 20 | +0.0001 | [-0.0038, +0.0040] | tied |
| pqk1_cv minus rbf_cv | rad-dino | q128 | 20 | +0.0009 | [-0.0022, +0.0040] | tied |
