# C13 summary: patient-clustered bootstrap intervals (reading of RUNBOOK row C13)

Store: 240 of 240 runs; 2000 resamples of the subject ids across all seeds of an encoder.
Validity (unchanged columns against parts_b, amended rule): mean absolute AUC difference 3.3e-05, largest 0.0028 over 1200 entries (valid).

**Reading: the intervals of B do not all hold** (7 of 24 contrasts change class; smallest clustered-to-seed width ratio 0.54, largest 1.24).

| encoder | regime | contrast | estimate | clustered 95% | class | seed t 95% (parts_b) | class | width ratio |
|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | small(4,8,12) | HB_cv_select minus C7t_cv_select | -0.0006 | [-0.0025, +0.0012] | contains 0 | [-0.0033, +0.0020] | contains 0 | 0.69 |
| medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | +0.0007 | [-0.0023, +0.0038] | contains 0 | [-0.0017, +0.0032] | contains 0 | 1.24 |
| medsiglip-448-v2 | small(4,8,12) | HB_cka_select minus C7t_cka_select | +0.0034 | [+0.0008, +0.0060] | above 0 | [+0.0007, +0.0060] | above 0 | 0.97 |
| medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | -0.0035 | [-0.0057, -0.0013] | below 0 | [-0.0070, +0.0001] | contains 0 | 0.62 |
| medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | +0.0001 | [-0.0009, +0.0012] | contains 0 | [-0.0009, +0.0012] | contains 0 | 1.02 |
| medsiglip-448-v2 | small(4,8,12) | HB_alignf minus rbf_cv | -0.0092 | [-0.0139, -0.0043] | below 0 | [-0.0152, -0.0031] | below 0 | 0.79 |
| medsiglip-448-v2 | large(64,128,256) | HB_cv_select minus C7t_cv_select | -0.0012 | [-0.0033, +0.0009] | contains 0 | [-0.0034, +0.0010] | contains 0 | 0.97 |
| medsiglip-448-v2 | large(64,128,256) | HB_alignf minus C7t_alignf | +0.0022 | [-0.0002, +0.0045] | contains 0 | [+0.0000, +0.0043] | above 0 | 1.09 |
| medsiglip-448-v2 | large(64,128,256) | HB_cka_select minus C7t_cka_select | +0.0017 | [-0.0007, +0.0041] | contains 0 | [-0.0003, +0.0037] | contains 0 | 1.19 |
| medsiglip-448-v2 | large(64,128,256) | pqk_cv minus rbf_cv | +0.0007 | [-0.0016, +0.0028] | contains 0 | [-0.0014, +0.0028] | contains 0 | 1.07 |
| medsiglip-448-v2 | large(64,128,256) | fid_cv minus rbf_cv | +0.0010 | [-0.0003, +0.0023] | contains 0 | [-0.0003, +0.0023] | contains 0 | 0.99 |
| medsiglip-448-v2 | large(64,128,256) | HB_alignf minus rbf_cv | +0.0025 | [+0.0001, +0.0049] | above 0 | [-0.0005, +0.0055] | contains 0 | 0.80 |
| rad-dino | small(4,8,12) | HB_cv_select minus C7t_cv_select | -0.0017 | [-0.0033, -0.0004] | below 0 | [-0.0038, +0.0003] | contains 0 | 0.73 |
| rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | +0.0034 | [+0.0004, +0.0063] | above 0 | [-0.0001, +0.0068] | contains 0 | 0.87 |
| rad-dino | small(4,8,12) | HB_cka_select minus C7t_cka_select | -0.0004 | [-0.0024, +0.0016] | contains 0 | [-0.0021, +0.0013] | contains 0 | 1.17 |
| rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | -0.0019 | [-0.0044, +0.0003] | contains 0 | [-0.0046, +0.0008] | contains 0 | 0.89 |
| rad-dino | small(4,8,12) | fid_cv minus rbf_cv | +0.0005 | [-0.0007, +0.0016] | contains 0 | [-0.0007, +0.0017] | contains 0 | 0.97 |
| rad-dino | small(4,8,12) | HB_alignf minus rbf_cv | -0.0013 | [-0.0039, +0.0013] | contains 0 | [-0.0036, +0.0010] | contains 0 | 1.14 |
| rad-dino | large(64,128,256) | HB_cv_select minus C7t_cv_select | +0.0020 | [+0.0001, +0.0040] | above 0 | [-0.0015, +0.0057] | contains 0 | 0.54 |
| rad-dino | large(64,128,256) | HB_alignf minus C7t_alignf | +0.0018 | [-0.0007, +0.0044] | contains 0 | [-0.0013, +0.0049] | contains 0 | 0.83 |
| rad-dino | large(64,128,256) | HB_cka_select minus C7t_cka_select | +0.0016 | [-0.0008, +0.0040] | contains 0 | [-0.0016, +0.0047] | contains 0 | 0.76 |
| rad-dino | large(64,128,256) | pqk_cv minus rbf_cv | +0.0011 | [-0.0009, +0.0031] | contains 0 | [-0.0018, +0.0040] | contains 0 | 0.69 |
| rad-dino | large(64,128,256) | fid_cv minus rbf_cv | +0.0005 | [-0.0007, +0.0016] | contains 0 | [-0.0009, +0.0019] | contains 0 | 0.82 |
| rad-dino | large(64,128,256) | HB_alignf minus rbf_cv | +0.0026 | [+0.0003, +0.0048] | above 0 | [-0.0005, +0.0057] | contains 0 | 0.73 |
