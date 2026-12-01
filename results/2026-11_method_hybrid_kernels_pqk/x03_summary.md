# X03 summary: train 2008 to 2013, test 2014 to 2016 (reading of RUNBOOK row X03)

Runs: 120 of 120. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: the headline conclusions transfer under temporal shift** (0 of 36 cell contrasts differ in class and by more than 0.005).

Mean test AUC (cells q = 8, 12, 64 pooled): rbf_cv medsiglip-448-v2: 0.7287 (temporal) against 0.7386 (random split); rbf_cv rad-dino: 0.7171 (temporal) against 0.7290 (random split); pqk_cv medsiglip-448-v2: 0.7259 (temporal) against 0.7373 (random split); pqk_cv rad-dino: 0.7156 (temporal) against 0.7279 (random split); fid_cv medsiglip-448-v2: 0.7288 (temporal) against 0.7386 (random split); fid_cv rad-dino: 0.7169 (temporal) against 0.7290 (random split); HB_alignf medsiglip-448-v2: 0.7237 (temporal) against 0.7334 (random split); HB_alignf rad-dino: 0.7164 (temporal) against 0.7291 (random split); C7t_alignf medsiglip-448-v2: 0.7236 (temporal) against 0.7316 (random split); C7t_alignf rad-dino: 0.7162 (temporal) against 0.7274 (random split)

| contrast | encoder | cell | temporal | 95% interval | class | random split | class | delta |
|---|---|---|---|---|---|---|---|---|
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q8 | +0.0005 | [-0.0011, +0.0021] | tied | +0.0012 | tied | -0.0007 |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q12 | -0.0010 | [-0.0034, +0.0014] | tied | -0.0006 | tied | -0.0004 |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q64 | -0.0026 | [-0.0041, -0.0011] | behind | -0.0002 | tied | -0.0023 |
| HB_cv_select minus bar_cvsel | rad-dino | q8 | -0.0006 | [-0.0021, +0.0009] | tied | -0.0015 | tied | +0.0010 |
| HB_cv_select minus bar_cvsel | rad-dino | q12 | -0.0031 | [-0.0059, -0.0003] | behind | -0.0047 | behind | +0.0016 |
| HB_cv_select minus bar_cvsel | rad-dino | q64 | -0.0001 | [-0.0028, +0.0025] | tied | -0.0004 | tied | +0.0003 |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q8 | +0.0006 | [-0.0008, +0.0021] | tied | +0.0010 | tied | -0.0004 |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q12 | +0.0011 | [-0.0013, +0.0035] | tied | +0.0003 | tied | +0.0008 |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q64 | -0.0009 | [-0.0029, +0.0010] | tied | -0.0010 | tied | +0.0001 |
| HB_cv_select minus C7t_cv_select | rad-dino | q8 | +0.0001 | [-0.0014, +0.0016] | tied | -0.0003 | tied | +0.0004 |
| HB_cv_select minus C7t_cv_select | rad-dino | q12 | -0.0019 | [-0.0043, +0.0004] | tied | -0.0034 | tied | +0.0015 |
| HB_cv_select minus C7t_cv_select | rad-dino | q64 | +0.0005 | [-0.0024, +0.0034] | tied | +0.0024 | tied | -0.0019 |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q8 | +0.0017 | [-0.0006, +0.0040] | tied | +0.0037 | tied | -0.0020 |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q12 | -0.0015 | [-0.0041, +0.0010] | tied | -0.0012 | tied | -0.0003 |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q64 | +0.0002 | [-0.0020, +0.0024] | tied | +0.0029 | tied | -0.0027 |
| HB_alignf minus C7t_alignf | rad-dino | q8 | +0.0010 | [-0.0019, +0.0040] | tied | +0.0035 | tied | -0.0025 |
| HB_alignf minus C7t_alignf | rad-dino | q12 | +0.0008 | [-0.0022, +0.0038] | tied | +0.0016 | tied | -0.0008 |
| HB_alignf minus C7t_alignf | rad-dino | q64 | -0.0011 | [-0.0034, +0.0013] | tied | +0.0001 | tied | -0.0011 |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q8 | +0.0049 | [+0.0006, +0.0092] | ahead | +0.0048 | tied | +0.0001 |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q12 | +0.0036 | [+0.0000, +0.0071] | ahead | +0.0064 | ahead | -0.0029 |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q64 | -0.0004 | [-0.0026, +0.0018] | tied | +0.0020 | tied | -0.0024 |
| HB_cka_select minus C7t_cka_select | rad-dino | q8 | +0.0008 | [-0.0022, +0.0037] | tied | -0.0016 | tied | +0.0023 |
| HB_cka_select minus C7t_cka_select | rad-dino | q12 | +0.0045 | [-0.0010, +0.0099] | tied | -0.0003 | tied | +0.0048 |
| HB_cka_select minus C7t_cka_select | rad-dino | q64 | +0.0025 | [-0.0014, +0.0064] | tied | +0.0011 | tied | +0.0014 |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q8 | -0.0032 | [-0.0060, -0.0004] | behind | -0.0014 | tied | -0.0018 |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q12 | -0.0038 | [-0.0067, -0.0008] | behind | -0.0023 | tied | -0.0015 |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q64 | -0.0016 | [-0.0033, +0.0002] | tied | -0.0001 | tied | -0.0015 |
| pqk_cv minus rbf_cv | rad-dino | q8 | -0.0012 | [-0.0031, +0.0007] | tied | -0.0015 | tied | +0.0003 |
| pqk_cv minus rbf_cv | rad-dino | q12 | -0.0023 | [-0.0054, +0.0008] | tied | -0.0019 | tied | -0.0004 |
| pqk_cv minus rbf_cv | rad-dino | q64 | -0.0011 | [-0.0028, +0.0006] | tied | +0.0001 | tied | -0.0012 |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q8 | +0.0010 | [-0.0008, +0.0027] | tied | -0.0002 | tied | +0.0011 |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q12 | +0.0001 | [-0.0017, +0.0018] | tied | +0.0000 | tied | +0.0001 |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q64 | -0.0007 | [-0.0016, +0.0002] | tied | +0.0003 | tied | -0.0010 |
| fid_cv minus rbf_cv | rad-dino | q8 | -0.0001 | [-0.0011, +0.0010] | tied | -0.0002 | tied | +0.0001 |
| fid_cv minus rbf_cv | rad-dino | q12 | +0.0007 | [-0.0017, +0.0030] | tied | +0.0012 | tied | -0.0005 |
| fid_cv minus rbf_cv | rad-dino | q64 | -0.0013 | [-0.0024, -0.0003] | tied | -0.0009 | tied | -0.0004 |
