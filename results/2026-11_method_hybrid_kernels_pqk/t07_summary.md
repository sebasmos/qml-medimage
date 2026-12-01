# T07 summary: trainable circuit (reading of RUNBOOK row T07; q = 64 variant see the amendment in RUNBOOK)

Runs: 120 of 120. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: no effect.**

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| pqkT minus pqkU | medsiglip-448-v2 | q4 | 20 | +0.0032 | [-0.0035, +0.0098] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q8 | 20 | -0.0000 | [-0.0003, +0.0003] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q12 | 20 | -0.0001 | [-0.0004, +0.0002] | tied |
| pqkT minus pqkU | rad-dino | q4 | 20 | +0.0007 | [-0.0000, +0.0015] | tied |
| pqkT minus pqkU | rad-dino | q8 | 20 | -0.0000 | [-0.0007, +0.0006] | tied |
| pqkT minus pqkU | rad-dino | q12 | 20 | -0.0003 | [-0.0009, +0.0004] | tied |
| fidT minus fidU | medsiglip-448-v2 | q4 | 20 | +0.0001 | [-0.0006, +0.0008] | tied |
| fidT minus fidU | medsiglip-448-v2 | q8 | 20 | -0.0006 | [-0.0020, +0.0008] | tied |
| fidT minus fidU | medsiglip-448-v2 | q12 | 20 | -0.0002 | [-0.0005, +0.0002] | tied |
| fidT minus fidU | rad-dino | q4 | 20 | +0.0002 | [-0.0003, +0.0007] | tied |
| fidT minus fidU | rad-dino | q8 | 20 | -0.0000 | [-0.0002, +0.0001] | tied |
| fidT minus fidU | rad-dino | q12 | 20 | -0.0000 | [-0.0001, +0.0001] | tied |
| pqkT minus pqkR | medsiglip-448-v2 | q4 | 20 | -0.0023 | [-0.0117, +0.0071] | tied |
| pqkT minus pqkR | medsiglip-448-v2 | q8 | 20 | +0.0072 | [+0.0001, +0.0142] | tied |
| pqkT minus pqkR | medsiglip-448-v2 | q12 | 20 | +0.0089 | [+0.0005, +0.0174] | tied |
| pqkT minus pqkR | rad-dino | q4 | 20 | +0.0026 | [-0.0080, +0.0131] | tied |
| pqkT minus pqkR | rad-dino | q8 | 20 | +0.0045 | [-0.0052, +0.0143] | tied |
| pqkT minus pqkR | rad-dino | q12 | 20 | +0.0060 | [-0.0033, +0.0154] | tied |
| fidT minus fidR | medsiglip-448-v2 | q4 | 20 | +0.0026 | [-0.0056, +0.0107] | tied |
| fidT minus fidR | medsiglip-448-v2 | q8 | 20 | +0.0058 | [-0.0030, +0.0146] | tied |
| fidT minus fidR | medsiglip-448-v2 | q12 | 20 | +0.0115 | [+0.0028, +0.0201] | tied |
| fidT minus fidR | rad-dino | q4 | 20 | +0.0064 | [-0.0049, +0.0178] | tied |
| fidT minus fidR | rad-dino | q8 | 20 | +0.0065 | [-0.0050, +0.0180] | tied |
| fidT minus fidR | rad-dino | q12 | 20 | +0.0073 | [-0.0020, +0.0166] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q4 | 20 | -0.0047 | [-0.0100, +0.0005] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q8 | 20 | +0.0011 | [-0.0017, +0.0039] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q12 | 20 | -0.0002 | [-0.0019, +0.0015] | tied |
| pqkT minus rbf_cv | rad-dino | q4 | 20 | -0.0039 | [-0.0070, -0.0009] | tied |
| pqkT minus rbf_cv | rad-dino | q8 | 20 | -0.0031 | [-0.0056, -0.0006] | tied |
| pqkT minus rbf_cv | rad-dino | q12 | 20 | -0.0010 | [-0.0044, +0.0023] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q4 | 20 | +0.0003 | [-0.0021, +0.0026] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q8 | 20 | +0.0004 | [-0.0019, +0.0027] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q12 | 20 | +0.0017 | [-0.0002, +0.0037] | tied |
| fidT minus rbf_cv | rad-dino | q4 | 20 | +0.0006 | [-0.0016, +0.0028] | tied |
| fidT minus rbf_cv | rad-dino | q8 | 20 | -0.0006 | [-0.0030, +0.0018] | tied |
| fidT minus rbf_cv | rad-dino | q12 | 20 | -0.0000 | [-0.0016, +0.0015] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q4 | 20 | +0.0020 | [-0.0045, +0.0084] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q8 | 20 | +0.0024 | [-0.0002, +0.0051] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q12 | 20 | +0.0021 | [-0.0004, +0.0046] | tied |
| pqkT minus pqk_cv | rad-dino | q4 | 20 | -0.0017 | [-0.0049, +0.0015] | tied |
| pqkT minus pqk_cv | rad-dino | q8 | 20 | -0.0015 | [-0.0047, +0.0016] | tied |
| pqkT minus pqk_cv | rad-dino | q12 | 20 | +0.0009 | [-0.0028, +0.0045] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q4 | 20 | -0.0003 | [-0.0035, +0.0028] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q8 | 20 | +0.0006 | [-0.0009, +0.0020] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q12 | 20 | +0.0017 | [-0.0009, +0.0043] | tied |
| fidT minus fid_cv | rad-dino | q4 | 20 | +0.0000 | [-0.0023, +0.0024] | tied |
| fidT minus fid_cv | rad-dino | q8 | 20 | -0.0004 | [-0.0036, +0.0027] | tied |
| fidT minus fid_cv | rad-dino | q12 | 20 | -0.0012 | [-0.0032, +0.0008] | tied |
