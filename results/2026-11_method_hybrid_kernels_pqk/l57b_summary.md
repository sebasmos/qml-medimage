# L57b summary: per-feature bandwidth by coordinate search on the cross-validated F1 (reading of RUNBOOK row L57b)

Runs: 120 of 120. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: no lift** (0 of 6 cells ahead for a quantum kernel against the RBF with the same rule).

Features switched off (mean count): fid_ard q=4: 0.38 of 4 switched off; fid_ard q=8: 0.93 of 8 switched off; fid_ard q=12: 1.60 of 12 switched off; pqk_ard q=4: 0.50 of 4 switched off; pqk_ard q=8: 0.85 of 8 switched off; pqk_ard q=12: 0.95 of 12 switched off; rbf_ard q=4: 0.47 of 4 switched off; rbf_ard q=8: 0.82 of 8 switched off; rbf_ard q=12: 0.95 of 12 switched off

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| fid_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q4 | 20 | -0.0016 | [-0.0132, +0.0100] | tied |
| fid_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q8 | 20 | +0.0000 | [-0.0102, +0.0102] | tied |
| fid_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q12 | 20 | -0.0053 | [-0.0113, +0.0007] | tied |
| fid_ard(F1) minus rbf_ard(F1) | rad-dino | q4 | 20 | +0.0020 | [-0.0111, +0.0152] | tied |
| fid_ard(F1) minus rbf_ard(F1) | rad-dino | q8 | 20 | +0.0006 | [-0.0110, +0.0123] | tied |
| fid_ard(F1) minus rbf_ard(F1) | rad-dino | q12 | 20 | +0.0017 | [-0.0028, +0.0062] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q4 | 20 | -0.0043 | [-0.0142, +0.0056] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q8 | 20 | +0.0059 | [-0.0033, +0.0152] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | medsiglip-448-v2 | q12 | 20 | +0.0004 | [-0.0059, +0.0068] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | rad-dino | q4 | 20 | -0.0083 | [-0.0288, +0.0122] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | rad-dino | q8 | 20 | +0.0043 | [-0.0089, +0.0176] | tied |
| pqk_ard(F1) minus rbf_ard(F1) | rad-dino | q12 | 20 | +0.0055 | [-0.0015, +0.0125] | tied |
| fid_ard(F1) minus fid_cv | medsiglip-448-v2 | q4 | 20 | -0.0088 | [-0.0199, +0.0024] | tied |
| fid_ard(F1) minus fid_cv | medsiglip-448-v2 | q8 | 20 | -0.0106 | [-0.0190, -0.0023] | tied |
| fid_ard(F1) minus fid_cv | medsiglip-448-v2 | q12 | 20 | -0.0090 | [-0.0173, -0.0007] | tied |
| fid_ard(F1) minus fid_cv | rad-dino | q4 | 20 | -0.0068 | [-0.0160, +0.0025] | tied |
| fid_ard(F1) minus fid_cv | rad-dino | q8 | 20 | -0.0103 | [-0.0225, +0.0020] | tied |
| fid_ard(F1) minus fid_cv | rad-dino | q12 | 20 | -0.0102 | [-0.0194, -0.0011] | tied |
| pqk_ard(F1) minus pqk_cv | medsiglip-448-v2 | q4 | 20 | -0.0042 | [-0.0178, +0.0095] | tied |
| pqk_ard(F1) minus pqk_cv | medsiglip-448-v2 | q8 | 20 | -0.0036 | [-0.0083, +0.0012] | tied |
| pqk_ard(F1) minus pqk_cv | medsiglip-448-v2 | q12 | 20 | -0.0010 | [-0.0059, +0.0040] | tied |
| pqk_ard(F1) minus pqk_cv | rad-dino | q4 | 20 | -0.0142 | [-0.0277, -0.0007] | tied |
| pqk_ard(F1) minus pqk_cv | rad-dino | q8 | 20 | -0.0052 | [-0.0119, +0.0014] | tied |
| pqk_ard(F1) minus pqk_cv | rad-dino | q12 | 20 | -0.0034 | [-0.0118, +0.0051] | tied |
| rbf_ard(F1) minus rbf_cv | medsiglip-448-v2 | q4 | 20 | -0.0066 | [-0.0135, +0.0003] | tied |
| rbf_ard(F1) minus rbf_cv | medsiglip-448-v2 | q8 | 20 | -0.0109 | [-0.0201, -0.0016] | tied |
| rbf_ard(F1) minus rbf_cv | medsiglip-448-v2 | q12 | 20 | -0.0037 | [-0.0086, +0.0013] | tied |
| rbf_ard(F1) minus rbf_cv | rad-dino | q4 | 20 | -0.0082 | [-0.0223, +0.0059] | tied |
| rbf_ard(F1) minus rbf_cv | rad-dino | q8 | 20 | -0.0111 | [-0.0238, +0.0016] | tied |
| rbf_ard(F1) minus rbf_cv | rad-dino | q12 | 20 | -0.0108 | [-0.0200, -0.0015] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q4 | 20 | +0.0033 | [+0.0006, +0.0060] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q8 | 20 | -0.0007 | [-0.0035, +0.0021] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q12 | 20 | +0.0000 | [-0.0031, +0.0032] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | rad-dino | q4 | 20 | -0.0019 | [-0.0053, +0.0014] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | rad-dino | q8 | 20 | -0.0058 | [-0.0101, -0.0016] | tied |
| fid_ard(KTA) minus rbf_ard(KTA) | rad-dino | q12 | 20 | -0.0038 | [-0.0082, +0.0005] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q4 | 20 | -0.0008 | [-0.0050, +0.0035] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q8 | 20 | -0.0014 | [-0.0050, +0.0023] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | medsiglip-448-v2 | q12 | 20 | +0.0009 | [-0.0030, +0.0047] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | rad-dino | q4 | 20 | -0.0039 | [-0.0094, +0.0016] | tied |
| pqk_ard(KTA) minus rbf_ard(KTA) | rad-dino | q8 | 20 | -0.0045 | [-0.0076, -0.0014] | behind |
| pqk_ard(KTA) minus rbf_ard(KTA) | rad-dino | q12 | 20 | -0.0021 | [-0.0061, +0.0019] | tied |
