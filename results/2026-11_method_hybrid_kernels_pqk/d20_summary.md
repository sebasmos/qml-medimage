# D20 summary: deterministic tie-break among near-equal CV candidates (reading of RUNBOOK row D20)

Runs: 480 of 480. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).
**Reading: the tie-break is material** arm first: 2 of 24 regime contrasts moved (largest change 0.0023), runs 240; arm last: 3 of 24 regime contrasts moved (largest change 0.0022), runs 240.


## arm first: runs 240 of 240; share of runs whose pick changed: fid_cv 0.15, pqk_cv 0.72

## arm last: runs 240 of 240; share of runs whose pick changed: fid_cv 0.16, pqk_cv 0.63

| arm | contrast | encoder | cell | tie-break | parts_b | change | flip |
|---|---|---|---|---|---|---|---|
| first | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | small(4,8,12) | +0.0012 | -0.0005 | +0.0017 | yes |
| first | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | large(64,128,256) | -0.0013 | -0.0012 | -0.0001 |  |
| first | HB_cv_select minus bar_cvsel | rad-dino | small(4,8,12) | +0.0002 | -0.0021 | +0.0023 | yes |
| first | HB_cv_select minus bar_cvsel | rad-dino | large(64,128,256) | +0.0016 | +0.0013 | +0.0002 |  |
| first | HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | small(4,8,12) | -0.0003 | -0.0006 | +0.0003 |  |
| first | HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | large(64,128,256) | -0.0007 | -0.0012 | +0.0005 |  |
| first | HB_cv_select minus C7t_cv_select | rad-dino | small(4,8,12) | -0.0007 | -0.0017 | +0.0010 |  |
| first | HB_cv_select minus C7t_cv_select | rad-dino | large(64,128,256) | +0.0020 | +0.0021 | -0.0001 |  |
| first | HB_alignf minus C7t_alignf | medsiglip-448-v2 | small(4,8,12) | +0.0011 | +0.0007 | +0.0004 |  |
| first | HB_alignf minus C7t_alignf | medsiglip-448-v2 | large(64,128,256) | +0.0025 | +0.0022 | +0.0003 |  |
| first | HB_alignf minus C7t_alignf | rad-dino | small(4,8,12) | +0.0029 | +0.0034 | -0.0004 |  |
| first | HB_alignf minus C7t_alignf | rad-dino | large(64,128,256) | +0.0017 | +0.0018 | -0.0001 |  |
| first | HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | small(4,8,12) | +0.0038 | +0.0034 | +0.0004 |  |
| first | HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | large(64,128,256) | +0.0015 | +0.0017 | -0.0001 |  |
| first | HB_cka_select minus C7t_cka_select | rad-dino | small(4,8,12) | -0.0010 | -0.0004 | -0.0006 |  |
| first | HB_cka_select minus C7t_cka_select | rad-dino | large(64,128,256) | +0.0019 | +0.0016 | +0.0003 |  |
| first | pqk_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | -0.0028 | -0.0035 | +0.0006 |  |
| first | pqk_cv minus rbf_cv | medsiglip-448-v2 | large(64,128,256) | +0.0005 | +0.0007 | -0.0002 |  |
| first | pqk_cv minus rbf_cv | rad-dino | small(4,8,12) | -0.0021 | -0.0019 | -0.0002 |  |
| first | pqk_cv minus rbf_cv | rad-dino | large(64,128,256) | +0.0023 | +0.0011 | +0.0012 |  |
| first | fid_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | +0.0013 | +0.0001 | +0.0011 |  |
| first | fid_cv minus rbf_cv | medsiglip-448-v2 | large(64,128,256) | +0.0000 | +0.0010 | -0.0010 |  |
| first | fid_cv minus rbf_cv | rad-dino | small(4,8,12) | +0.0004 | +0.0005 | -0.0002 |  |
| first | fid_cv minus rbf_cv | rad-dino | large(64,128,256) | +0.0007 | +0.0005 | +0.0003 |  |
| last | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | small(4,8,12) | +0.0010 | -0.0005 | +0.0015 | yes |
| last | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | large(64,128,256) | +0.0000 | -0.0012 | +0.0012 | yes |
| last | HB_cv_select minus bar_cvsel | rad-dino | small(4,8,12) | -0.0017 | -0.0021 | +0.0004 |  |
| last | HB_cv_select minus bar_cvsel | rad-dino | large(64,128,256) | +0.0006 | +0.0013 | -0.0007 |  |
| last | HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | small(4,8,12) | -0.0010 | -0.0006 | -0.0004 |  |
| last | HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | large(64,128,256) | -0.0009 | -0.0012 | +0.0003 |  |
| last | HB_cv_select minus C7t_cv_select | rad-dino | small(4,8,12) | -0.0018 | -0.0017 | -0.0000 |  |
| last | HB_cv_select minus C7t_cv_select | rad-dino | large(64,128,256) | +0.0021 | +0.0021 | -0.0000 |  |
| last | HB_alignf minus C7t_alignf | medsiglip-448-v2 | small(4,8,12) | +0.0017 | +0.0007 | +0.0010 |  |
| last | HB_alignf minus C7t_alignf | medsiglip-448-v2 | large(64,128,256) | +0.0020 | +0.0022 | -0.0001 |  |
| last | HB_alignf minus C7t_alignf | rad-dino | small(4,8,12) | +0.0037 | +0.0034 | +0.0003 |  |
| last | HB_alignf minus C7t_alignf | rad-dino | large(64,128,256) | +0.0021 | +0.0018 | +0.0003 |  |
| last | HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | small(4,8,12) | +0.0031 | +0.0034 | -0.0003 |  |
| last | HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | large(64,128,256) | +0.0015 | +0.0017 | -0.0001 |  |
| last | HB_cka_select minus C7t_cka_select | rad-dino | small(4,8,12) | +0.0003 | -0.0004 | +0.0007 |  |
| last | HB_cka_select minus C7t_cka_select | rad-dino | large(64,128,256) | +0.0018 | +0.0016 | +0.0002 |  |
| last | pqk_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | -0.0013 | -0.0035 | +0.0022 |  |
| last | pqk_cv minus rbf_cv | medsiglip-448-v2 | large(64,128,256) | +0.0007 | +0.0007 | -0.0000 |  |
| last | pqk_cv minus rbf_cv | rad-dino | small(4,8,12) | -0.0009 | -0.0019 | +0.0010 |  |
| last | pqk_cv minus rbf_cv | rad-dino | large(64,128,256) | +0.0020 | +0.0011 | +0.0008 |  |
| last | fid_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | +0.0008 | +0.0001 | +0.0007 |  |
| last | fid_cv minus rbf_cv | medsiglip-448-v2 | large(64,128,256) | +0.0012 | +0.0010 | +0.0002 |  |
| last | fid_cv minus rbf_cv | rad-dino | small(4,8,12) | +0.0012 | +0.0005 | +0.0007 |  |
| last | fid_cv minus rbf_cv | rad-dino | large(64,128,256) | +0.0014 | +0.0005 | +0.0010 |  |
