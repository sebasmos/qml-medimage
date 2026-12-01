# L57 summary: per-feature bandwidth by kernel-target alignment (reading of RUNBOOK row L57)

Runs: 120 of 120. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: no lift** (0 of 6 cells ahead for a quantum kernel against rbf_ard).

Features switched off (mean count): fid_ard q=4: 0.50 of 4 switched off; fid_ard q=8: 1.23 of 8 switched off; fid_ard q=12: 1.88 of 12 switched off; pqk_ard q=4: 0.30 of 4 switched off; pqk_ard q=8: 0.75 of 8 switched off; pqk_ard q=12: 1.60 of 12 switched off; rbf_ard q=4: 0.12 of 4 switched off; rbf_ard q=8: 0.35 of 8 switched off; rbf_ard q=12: 1.00 of 12 switched off

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| fid_ard minus fid_cv | medsiglip-448-v2 | q4 | 20 | +0.0032 | [+0.0011, +0.0053] | ahead |
| fid_ard minus fid_cv | medsiglip-448-v2 | q8 | 20 | -0.0009 | [-0.0046, +0.0027] | tied |
| fid_ard minus fid_cv | medsiglip-448-v2 | q12 | 20 | -0.0009 | [-0.0038, +0.0021] | tied |
| fid_ard minus fid_cv | rad-dino | q4 | 20 | -0.0032 | [-0.0088, +0.0025] | tied |
| fid_ard minus fid_cv | rad-dino | q8 | 20 | -0.0083 | [-0.0155, -0.0011] | tied |
| fid_ard minus fid_cv | rad-dino | q12 | 20 | -0.0107 | [-0.0179, -0.0034] | behind |
| pqk_ard minus pqk_cv | medsiglip-448-v2 | q4 | 20 | +0.0049 | [-0.0008, +0.0106] | tied |
| pqk_ard minus pqk_cv | medsiglip-448-v2 | q8 | 20 | +0.0004 | [-0.0035, +0.0042] | tied |
| pqk_ard minus pqk_cv | medsiglip-448-v2 | q12 | 20 | +0.0012 | [-0.0023, +0.0046] | tied |
| pqk_ard minus pqk_cv | rad-dino | q4 | 20 | -0.0025 | [-0.0085, +0.0036] | tied |
| pqk_ard minus pqk_cv | rad-dino | q8 | 20 | -0.0052 | [-0.0105, +0.0001] | tied |
| pqk_ard minus pqk_cv | rad-dino | q12 | 20 | -0.0075 | [-0.0146, -0.0004] | tied |
| rbf_ard minus rbf_cv | medsiglip-448-v2 | q4 | 20 | +0.0008 | [-0.0014, +0.0031] | tied |
| rbf_ard minus rbf_cv | medsiglip-448-v2 | q8 | 20 | -0.0009 | [-0.0056, +0.0038] | tied |
| rbf_ard minus rbf_cv | medsiglip-448-v2 | q12 | 20 | -0.0014 | [-0.0054, +0.0026] | tied |
| rbf_ard minus rbf_cv | rad-dino | q4 | 20 | -0.0009 | [-0.0043, +0.0024] | tied |
| rbf_ard minus rbf_cv | rad-dino | q8 | 20 | -0.0024 | [-0.0070, +0.0022] | tied |
| rbf_ard minus rbf_cv | rad-dino | q12 | 20 | -0.0063 | [-0.0135, +0.0008] | tied |
| fid_ard minus rbf_ard | medsiglip-448-v2 | q4 | 20 | +0.0031 | [+0.0003, +0.0059] | tied |
| fid_ard minus rbf_ard | medsiglip-448-v2 | q8 | 20 | -0.0002 | [-0.0030, +0.0025] | tied |
| fid_ard minus rbf_ard | medsiglip-448-v2 | q12 | 20 | +0.0003 | [-0.0030, +0.0036] | tied |
| fid_ard minus rbf_ard | rad-dino | q4 | 20 | -0.0017 | [-0.0050, +0.0016] | tied |
| fid_ard minus rbf_ard | rad-dino | q8 | 20 | -0.0060 | [-0.0101, -0.0018] | behind |
| fid_ard minus rbf_ard | rad-dino | q12 | 20 | -0.0031 | [-0.0070, +0.0008] | tied |
| pqk_ard minus rbf_ard | medsiglip-448-v2 | q4 | 20 | -0.0014 | [-0.0056, +0.0027] | tied |
| pqk_ard minus rbf_ard | medsiglip-448-v2 | q8 | 20 | -0.0003 | [-0.0039, +0.0034] | tied |
| pqk_ard minus rbf_ard | medsiglip-448-v2 | q12 | 20 | +0.0006 | [-0.0032, +0.0045] | tied |
| pqk_ard minus rbf_ard | rad-dino | q4 | 20 | -0.0037 | [-0.0092, +0.0019] | tied |
| pqk_ard minus rbf_ard | rad-dino | q8 | 20 | -0.0043 | [-0.0073, -0.0014] | behind |
| pqk_ard minus rbf_ard | rad-dino | q12 | 20 | -0.0027 | [-0.0067, +0.0012] | tied |
