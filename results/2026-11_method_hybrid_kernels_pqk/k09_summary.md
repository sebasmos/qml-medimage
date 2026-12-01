# K09 summary: more learners (reading of RUNBOOK row K09)

Runs: 160 of 160. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

Validity (unchanged columns against parts_b, amended rule): mean absolute AUC difference 2.7e-05, largest 0.0028 over 640 entries (valid). bar_cvsel, gb, rf and lr are excluded (tree-model splits flip with last-bit changes; reruns of the same code differ by up to 0.03 AUC per run there).

**Reading: the classical bar holds** (0 cells ahead).

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| pqk_cv minus bar2_cvsel | medsiglip-448-v2 | small(8,12) | 20 | -0.0015 | [-0.0043, +0.0014] | tied |
| pqk_cv minus bar2_cvsel | medsiglip-448-v2 | q64 | 20 | -0.0008 | [-0.0044, +0.0028] | tied |
| pqk_cv minus bar2_cvsel | medsiglip-448-v2 | q256 | 20 | +0.0013 | [-0.0063, +0.0089] | tied |
| pqk_cv minus bar2_cvsel | rad-dino | small(8,12) | 20 | -0.0019 | [-0.0063, +0.0025] | tied |
| pqk_cv minus bar2_cvsel | rad-dino | q64 | 20 | +0.0041 | [-0.0033, +0.0114] | tied |
| pqk_cv minus bar2_cvsel | rad-dino | q256 | 19 | +0.0123 | [+0.0014, +0.0232] | tied |
| fid_cv minus bar2_cvsel | medsiglip-448-v2 | small(8,12) | 20 | +0.0003 | [-0.0019, +0.0025] | tied |
| fid_cv minus bar2_cvsel | medsiglip-448-v2 | q64 | 20 | -0.0004 | [-0.0044, +0.0035] | tied |
| fid_cv minus bar2_cvsel | medsiglip-448-v2 | q256 | 20 | +0.0017 | [-0.0061, +0.0094] | tied |
| fid_cv minus bar2_cvsel | rad-dino | small(8,12) | 20 | +0.0003 | [-0.0035, +0.0041] | tied |
| fid_cv minus bar2_cvsel | rad-dino | q64 | 20 | +0.0030 | [-0.0033, +0.0093] | tied |
| fid_cv minus bar2_cvsel | rad-dino | q256 | 19 | +0.0117 | [+0.0012, +0.0221] | tied |
| HB_alignf minus bar2_cvsel | medsiglip-448-v2 | small(8,12) | 20 | -0.0084 | [-0.0156, -0.0012] | tied |
| HB_alignf minus bar2_cvsel | medsiglip-448-v2 | q64 | 20 | +0.0015 | [-0.0041, +0.0071] | tied |
| HB_alignf minus bar2_cvsel | medsiglip-448-v2 | q256 | 20 | +0.0031 | [-0.0041, +0.0103] | tied |
| HB_alignf minus bar2_cvsel | rad-dino | small(8,12) | 20 | -0.0008 | [-0.0048, +0.0032] | tied |
| HB_alignf minus bar2_cvsel | rad-dino | q64 | 20 | +0.0055 | [-0.0009, +0.0120] | tied |
| HB_alignf minus bar2_cvsel | rad-dino | q256 | 19 | +0.0134 | [+0.0026, +0.0242] | tied |
| krr_pqk_cv minus bar2_cvsel | medsiglip-448-v2 | small(8,12) | 20 | -0.0005 | [-0.0034, +0.0025] | tied |
| krr_pqk_cv minus bar2_cvsel | medsiglip-448-v2 | q64 | 20 | +0.0014 | [-0.0032, +0.0060] | tied |
| krr_pqk_cv minus bar2_cvsel | medsiglip-448-v2 | q256 | 20 | -0.0015 | [-0.0096, +0.0066] | tied |
| krr_pqk_cv minus bar2_cvsel | rad-dino | small(8,12) | 20 | +0.0005 | [-0.0033, +0.0043] | tied |
| krr_pqk_cv minus bar2_cvsel | rad-dino | q64 | 20 | +0.0029 | [-0.0047, +0.0106] | tied |
| krr_pqk_cv minus bar2_cvsel | rad-dino | q256 | 19 | +0.0109 | [-0.0002, +0.0221] | tied |
| krr_fid_cv minus bar2_cvsel | medsiglip-448-v2 | small(8,12) | 20 | +0.0015 | [-0.0010, +0.0039] | tied |
| krr_fid_cv minus bar2_cvsel | medsiglip-448-v2 | q64 | 20 | +0.0050 | [+0.0009, +0.0090] | tied |
| krr_fid_cv minus bar2_cvsel | medsiglip-448-v2 | q256 | 20 | -0.0007 | [-0.0089, +0.0074] | tied |
| krr_fid_cv minus bar2_cvsel | rad-dino | small(8,12) | 20 | +0.0016 | [-0.0012, +0.0044] | tied |
| krr_fid_cv minus bar2_cvsel | rad-dino | q64 | 20 | +0.0035 | [-0.0042, +0.0112] | tied |
| krr_fid_cv minus bar2_cvsel | rad-dino | q256 | 19 | +0.0095 | [-0.0033, +0.0223] | tied |
| krr_rbf_cv minus rbf_cv | medsiglip-448-v2 | small(8,12) | 20 | +0.0009 | [-0.0013, +0.0031] | tied |
| krr_rbf_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | +0.0041 | [+0.0005, +0.0078] | tied |
| krr_rbf_cv minus rbf_cv | medsiglip-448-v2 | q256 | 20 | +0.0058 | [+0.0010, +0.0107] | tied |
| krr_rbf_cv minus rbf_cv | rad-dino | small(8,12) | 20 | +0.0011 | [-0.0022, +0.0043] | tied |
| krr_rbf_cv minus rbf_cv | rad-dino | q64 | 20 | -0.0017 | [-0.0052, +0.0019] | tied |
| krr_rbf_cv minus rbf_cv | rad-dino | q256 | 19 | +0.0008 | [-0.0052, +0.0067] | tied |
| xgb_big minus gb | medsiglip-448-v2 | small(8,12) | 20 | +0.0139 | [+0.0064, +0.0214] | ahead |
| xgb_big minus gb | medsiglip-448-v2 | q64 | 20 | +0.0193 | [+0.0107, +0.0279] | ahead |
| xgb_big minus gb | medsiglip-448-v2 | q256 | 20 | +0.0167 | [+0.0067, +0.0267] | ahead |
| xgb_big minus gb | rad-dino | small(8,12) | 20 | +0.0111 | [+0.0059, +0.0163] | ahead |
| xgb_big minus gb | rad-dino | q64 | 20 | +0.0164 | [+0.0055, +0.0273] | ahead |
| xgb_big minus gb | rad-dino | q256 | 19 | +0.0212 | [+0.0112, +0.0312] | ahead |
| bar2_cvsel minus bar_cvsel | medsiglip-448-v2 | small(8,12) | 20 | +0.0006 | [-0.0013, +0.0025] | tied |
| bar2_cvsel minus bar_cvsel | medsiglip-448-v2 | q64 | 20 | +0.0010 | [-0.0021, +0.0041] | tied |
| bar2_cvsel minus bar_cvsel | medsiglip-448-v2 | q256 | 20 | -0.0022 | [-0.0099, +0.0055] | tied |
| bar2_cvsel minus bar_cvsel | rad-dino | small(8,12) | 20 | -0.0013 | [-0.0037, +0.0011] | tied |
| bar2_cvsel minus bar_cvsel | rad-dino | q64 | 20 | -0.0042 | [-0.0103, +0.0019] | tied |
| bar2_cvsel minus bar_cvsel | rad-dino | q256 | 19 | -0.0093 | [-0.0201, +0.0015] | tied |
