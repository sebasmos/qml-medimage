# L57b summary: per-feature bandwidth by coordinate search on the cross-validated F1 (reading of RUNBOOK row L57b)

Runs: 120 of 120. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: no lift** (0 of 6 cells ahead for a quantum kernel against the RBF with the same rule).

Features switched off (mean count): fid_ard q=4: 0.40 of 4 switched off; fid_ard q=8: 0.78 of 8 switched off; fid_ard q=12: 1.30 of 12 switched off; pqk_ard q=4: 0.42 of 4 switched off; pqk_ard q=8: 0.90 of 8 switched off; pqk_ard q=12: 0.97 of 12 switched off; rbf_ard q=4: 0.55 of 4 switched off; rbf_ard q=8: 0.85 of 8 switched off; rbf_ard q=12: 1.07 of 12 switched off

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| fid_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q4 | 20 | -0.0060 | [-0.0187, +0.0066] | tied |
| fid_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q8 | 20 | +0.0121 | [-0.0009, +0.0251] | tied |
| fid_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q12 | 20 | -0.0041 | [-0.0111, +0.0029] | tied |
| fid_ard(F1) minus rbf_ard(F1) | rad-dino | q4 | 20 | +0.0047 | [-0.0090, +0.0184] | tied |
| fid_ard(F1) minus rbf_ard(F1) | rad-dino | q8 | 20 | +0.0002 | [-0.0113, +0.0116] | tied |
| fid_ard(F1) minus rbf_ard(F1) | rad-dino | q12 | 20 | +0.0055 | [-0.0008, +0.0118] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q4 | 20 | -0.0025 | [-0.0112, +0.0062] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q8 | 20 | +0.0132 | [-0.0007, +0.0270] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q12 | 20 | -0.0004 | [-0.0063, +0.0056] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | rad-dino | q4 | 20 | -0.0020 | [-0.0177, +0.0136] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | rad-dino | q8 | 20 | +0.0056 | [-0.0076, +0.0188] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | rad-dino | q12 | 20 | +0.0056 | [-0.0014, +0.0127] | tied |
| fid_ard(F1) minus fid_cv | medsiglip-448-v2 | q4 | 20 | -0.0122 | [-0.0239, -0.0005] | tied |
| fid_ard(F1) minus fid_cv | medsiglip-448-v2 | q8 | 20 | -0.0062 | [-0.0127, +0.0002] | tied |
| fid_ard(F1) minus fid_cv | medsiglip-448-v2 | q12 | 20 | -0.0081 | [-0.0151, -0.0010] | tied |
| fid_ard(F1) minus fid_cv | rad-dino | q4 | 20 | -0.0065 | [-0.0157, +0.0027] | tied |
| fid_ard(F1) minus fid_cv | rad-dino | q8 | 20 | -0.0121 | [-0.0247, +0.0005] | tied |
| fid_ard(F1) minus fid_cv | rad-dino | q12 | 20 | -0.0064 | [-0.0151, +0.0023] | tied |
| pqk_ard(F1) minus pqk_cv | medsiglip-448-v2 | q4 | 20 | -0.0025 | [-0.0155, +0.0105] | tied |
| pqk_ard(F1) minus pqk_cv | medsiglip-448-v2 | q8 | 20 | -0.0038 | [-0.0083, +0.0007] | tied |
| pqk_ard(F1) minus pqk_cv | medsiglip-448-v2 | q12 | 20 | -0.0026 | [-0.0081, +0.0029] | tied |
| pqk_ard(F1) minus pqk_cv | rad-dino | q4 | 20 | -0.0105 | [-0.0205, -0.0006] | tied |
| pqk_ard(F1) minus pqk_cv | rad-dino | q8 | 20 | -0.0052 | [-0.0107, +0.0004] | tied |
| pqk_ard(F1) minus pqk_cv | rad-dino | q12 | 20 | -0.0035 | [-0.0115, +0.0046] | tied |
| rbf_ard(F1) minus rbf_cv | medsiglip-448-v2 | q4 | 20 | -0.0055 | [-0.0115, +0.0006] | tied |
| rbf_ard(F1) minus rbf_cv | medsiglip-448-v2 | q8 | 20 | -0.0185 | [-0.0322, -0.0048] | tied |
| rbf_ard(F1) minus rbf_cv | medsiglip-448-v2 | q12 | 20 | -0.0042 | [-0.0081, -0.0003] | tied |
| rbf_ard(F1) minus rbf_cv | rad-dino | q4 | 20 | -0.0107 | [-0.0251, +0.0038] | tied |
| rbf_ard(F1) minus rbf_cv | rad-dino | q8 | 20 | -0.0124 | [-0.0260, +0.0013] | tied |
| rbf_ard(F1) minus rbf_cv | rad-dino | q12 | 20 | -0.0106 | [-0.0182, -0.0031] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q4 | 20 | +0.0031 | [+0.0003, +0.0059] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q8 | 20 | -0.0002 | [-0.0030, +0.0025] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q12 | 20 | +0.0003 | [-0.0030, +0.0036] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | rad-dino | q4 | 20 | -0.0017 | [-0.0050, +0.0016] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | rad-dino | q8 | 20 | -0.0060 | [-0.0101, -0.0018] | behind |
| fid_ard(KTA) minus rbf_ard(KTA) | rad-dino | q12 | 20 | -0.0031 | [-0.0070, +0.0008] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q4 | 20 | -0.0014 | [-0.0056, +0.0027] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q8 | 20 | -0.0003 | [-0.0039, +0.0034] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q12 | 20 | +0.0006 | [-0.0032, +0.0045] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | rad-dino | q4 | 20 | -0.0037 | [-0.0092, +0.0019] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | rad-dino | q8 | 20 | -0.0043 | [-0.0073, -0.0014] | behind |
| pqk_ard(KTA) minus rbf_ard(KTA) | rad-dino | q12 | 20 | -0.0027 | [-0.0067, +0.0012] | tied |
