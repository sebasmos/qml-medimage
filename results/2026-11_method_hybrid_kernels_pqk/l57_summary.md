# L57 summary: per-feature bandwidth by kernel-target alignment (reading of RUNBOOK row L57)

Runs: 120 of 120. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: no lift** (0 of 6 cells ahead for a quantum kernel against rbf_ard).

Features switched off (mean count): fid_ard q=4: 0.50 of 4 switched off; fid_ard q=8: 1.23 of 8 switched off; fid_ard q=12: 1.88 of 12 switched off; pqk_ard q=4: 0.30 of 4 switched off; pqk_ard q=8: 0.78 of 8 switched off; pqk_ard q=12: 1.55 of 12 switched off; rbf_ard q=4: 0.12 of 4 switched off; rbf_ard q=8: 0.35 of 8 switched off; rbf_ard q=12: 1.00 of 12 switched off

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| fid_ard minus fid_cv | medsiglip-448-v2 | q4 | 20 | +0.0033 | [+0.0012, +0.0054] | ahead |
| fid_ard minus fid_cv | medsiglip-448-v2 | q8 | 20 | -0.0011 | [-0.0047, +0.0024] | tied |
| fid_ard minus fid_cv | medsiglip-448-v2 | q12 | 20 | -0.0013 | [-0.0046, +0.0020] | tied |
| fid_ard minus fid_cv | rad-dino | q4 | 20 | -0.0032 | [-0.0089, +0.0025] | tied |
| fid_ard minus fid_cv | rad-dino | q8 | 20 | -0.0080 | [-0.0148, -0.0012] | tied |
| fid_ard minus fid_cv | rad-dino | q12 | 20 | -0.0113 | [-0.0186, -0.0041] | behind |
| pqk_ard minus pqk_cv | medsiglip-448-v2 | q4 | 20 | +0.0065 | [-0.0002, +0.0132] | tied |
| pqk_ard minus pqk_cv | medsiglip-448-v2 | q8 | 20 | -0.0006 | [-0.0045, +0.0032] | tied |
| pqk_ard minus pqk_cv | medsiglip-448-v2 | q12 | 20 | +0.0018 | [-0.0018, +0.0053] | tied |
| pqk_ard minus pqk_cv | rad-dino | q4 | 20 | -0.0023 | [-0.0082, +0.0035] | tied |
| pqk_ard minus pqk_cv | rad-dino | q8 | 20 | -0.0053 | [-0.0107, +0.0001] | tied |
| pqk_ard minus pqk_cv | rad-dino | q12 | 20 | -0.0065 | [-0.0128, -0.0001] | tied |
| rbf_ard minus rbf_cv | medsiglip-448-v2 | q4 | 20 | +0.0006 | [-0.0017, +0.0028] | tied |
| rbf_ard minus rbf_cv | medsiglip-448-v2 | q8 | 20 | -0.0006 | [-0.0048, +0.0035] | tied |
| rbf_ard minus rbf_cv | medsiglip-448-v2 | q12 | 20 | -0.0014 | [-0.0053, +0.0026] | tied |
| rbf_ard minus rbf_cv | rad-dino | q4 | 20 | -0.0007 | [-0.0037, +0.0022] | tied |
| rbf_ard minus rbf_cv | rad-dino | q8 | 20 | -0.0024 | [-0.0069, +0.0022] | tied |
| rbf_ard minus rbf_cv | rad-dino | q12 | 20 | -0.0063 | [-0.0134, +0.0008] | tied |
| fid_ard minus rbf_ard | medsiglip-448-v2 | q4 | 20 | +0.0033 | [+0.0006, +0.0060] | tied |
| fid_ard minus rbf_ard | medsiglip-448-v2 | q8 | 20 | -0.0007 | [-0.0035, +0.0021] | tied |
| fid_ard minus rbf_ard | medsiglip-448-v2 | q12 | 20 | +0.0000 | [-0.0031, +0.0032] | tied |
| fid_ard minus rbf_ard | rad-dino | q4 | 20 | -0.0019 | [-0.0053, +0.0014] | tied |
| fid_ard minus rbf_ard | rad-dino | q8 | 20 | -0.0058 | [-0.0101, -0.0016] | tied |
| fid_ard minus rbf_ard | rad-dino | q12 | 20 | -0.0038 | [-0.0082, +0.0005] | tied |
| pqk_ard minus rbf_ard | medsiglip-448-v2 | q4 | 20 | -0.0008 | [-0.0050, +0.0035] | tied |
| pqk_ard minus rbf_ard | medsiglip-448-v2 | q8 | 20 | -0.0014 | [-0.0050, +0.0023] | tied |
| pqk_ard minus rbf_ard | medsiglip-448-v2 | q12 | 20 | +0.0009 | [-0.0030, +0.0047] | tied |
| pqk_ard minus rbf_ard | rad-dino | q4 | 20 | -0.0039 | [-0.0094, +0.0016] | tied |
| pqk_ard minus rbf_ard | rad-dino | q8 | 20 | -0.0045 | [-0.0076, -0.0014] | behind |
| pqk_ard minus rbf_ard | rad-dino | q12 | 20 | -0.0021 | [-0.0061, +0.0019] | tied |
