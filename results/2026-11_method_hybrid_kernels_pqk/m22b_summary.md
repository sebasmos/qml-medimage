# M22b summary: MinMax step fitted on the training rows only, full rerun of B (reading of RUNBOOK row M22b)

Runs: 240 of 240. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

**Reading: the transductive step is immaterial** (0 of 24 regime contrasts change by more than 0.002 or flip sign above 0.001); largest absolute change among regime contrasts 0.0007, among per-q contrasts 0.0015. The pinned results of B are kept as reported.

| contrast | encoder | cell | train-only | parts_b | change | flip |
|---|---|---|---|---|---|---|
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | small(4,8,12) | -0.0004 | -0.0005 | +0.0001 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | large(64,128,256) | -0.0019 | -0.0012 | -0.0007 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q4 | -0.0019 | -0.0020 | +0.0002 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q8 | +0.0013 | +0.0012 | +0.0001 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q12 | -0.0007 | -0.0006 | -0.0001 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q64 | -0.0004 | -0.0002 | -0.0001 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q128 | -0.0025 | -0.0018 | -0.0007 |  |
| HB_cv_select minus bar_cvsel | medsiglip-448-v2 | q256 | -0.0027 | -0.0016 | -0.0011 |  |
| HB_cv_select minus bar_cvsel | rad-dino | small(4,8,12) | -0.0020 | -0.0021 | +0.0001 |  |
| HB_cv_select minus bar_cvsel | rad-dino | large(64,128,256) | +0.0010 | +0.0013 | -0.0003 |  |
| HB_cv_select minus bar_cvsel | rad-dino | q4 | -0.0002 | -0.0001 | -0.0001 |  |
| HB_cv_select minus bar_cvsel | rad-dino | q8 | -0.0014 | -0.0015 | +0.0001 |  |
| HB_cv_select minus bar_cvsel | rad-dino | q12 | -0.0042 | -0.0047 | +0.0005 |  |
| HB_cv_select minus bar_cvsel | rad-dino | q64 | -0.0009 | -0.0004 | -0.0005 |  |
| HB_cv_select minus bar_cvsel | rad-dino | q128 | +0.0017 | +0.0018 | -0.0001 |  |
| HB_cv_select minus bar_cvsel | rad-dino | q256 | +0.0023 | +0.0025 | -0.0002 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | small(4,8,12) | -0.0006 | -0.0006 | -0.0000 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | large(64,128,256) | -0.0016 | -0.0012 | -0.0004 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q4 | -0.0031 | -0.0033 | +0.0001 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q8 | +0.0011 | +0.0010 | +0.0000 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q12 | +0.0001 | +0.0003 | -0.0002 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q64 | -0.0012 | -0.0010 | -0.0002 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q128 | -0.0014 | -0.0016 | +0.0002 |  |
| HB_cv_select minus C7t_cv_select | medsiglip-448-v2 | q256 | -0.0023 | -0.0010 | -0.0013 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | small(4,8,12) | -0.0016 | -0.0017 | +0.0001 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | large(64,128,256) | +0.0025 | +0.0021 | +0.0005 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | q4 | -0.0015 | -0.0014 | -0.0000 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | q8 | -0.0003 | -0.0003 | +0.0001 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | q12 | -0.0030 | -0.0034 | +0.0004 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | q64 | +0.0020 | +0.0024 | -0.0004 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | q128 | +0.0021 | +0.0018 | +0.0003 |  |
| HB_cv_select minus C7t_cv_select | rad-dino | q256 | +0.0035 | +0.0020 | +0.0015 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | small(4,8,12) | +0.0005 | +0.0007 | -0.0002 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | large(64,128,256) | +0.0020 | +0.0022 | -0.0002 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q4 | -0.0008 | -0.0003 | -0.0005 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q8 | +0.0037 | +0.0037 | +0.0000 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q12 | -0.0014 | -0.0012 | -0.0002 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q64 | +0.0026 | +0.0029 | -0.0003 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q128 | +0.0001 | +0.0005 | -0.0004 |  |
| HB_alignf minus C7t_alignf | medsiglip-448-v2 | q256 | +0.0032 | +0.0030 | +0.0002 |  |
| HB_alignf minus C7t_alignf | rad-dino | small(4,8,12) | +0.0034 | +0.0034 | +0.0001 |  |
| HB_alignf minus C7t_alignf | rad-dino | large(64,128,256) | +0.0019 | +0.0018 | +0.0001 |  |
| HB_alignf minus C7t_alignf | rad-dino | q4 | +0.0051 | +0.0050 | +0.0001 |  |
| HB_alignf minus C7t_alignf | rad-dino | q8 | +0.0035 | +0.0035 | -0.0000 |  |
| HB_alignf minus C7t_alignf | rad-dino | q12 | +0.0018 | +0.0016 | +0.0002 |  |
| HB_alignf minus C7t_alignf | rad-dino | q64 | +0.0001 | +0.0001 | +0.0001 |  |
| HB_alignf minus C7t_alignf | rad-dino | q128 | +0.0024 | +0.0025 | -0.0001 |  |
| HB_alignf minus C7t_alignf | rad-dino | q256 | +0.0032 | +0.0028 | +0.0004 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | small(4,8,12) | +0.0038 | +0.0034 | +0.0005 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | large(64,128,256) | +0.0014 | +0.0017 | -0.0002 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q4 | +0.0001 | -0.0011 | +0.0012 | yes |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q8 | +0.0053 | +0.0048 | +0.0006 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q12 | +0.0061 | +0.0064 | -0.0003 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q64 | +0.0015 | +0.0020 | -0.0004 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q128 | -0.0001 | +0.0003 | -0.0003 |  |
| HB_cka_select minus C7t_cka_select | medsiglip-448-v2 | q256 | +0.0028 | +0.0027 | +0.0001 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | small(4,8,12) | -0.0001 | -0.0004 | +0.0003 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | large(64,128,256) | +0.0020 | +0.0016 | +0.0004 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | q4 | +0.0006 | +0.0007 | -0.0001 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | q8 | -0.0010 | -0.0016 | +0.0006 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | q12 | +0.0000 | -0.0003 | +0.0004 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | q64 | +0.0011 | +0.0011 | -0.0000 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | q128 | +0.0021 | +0.0010 | +0.0011 |  |
| HB_cka_select minus C7t_cka_select | rad-dino | q256 | +0.0029 | +0.0027 | +0.0002 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | -0.0030 | -0.0035 | +0.0005 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | large(64,128,256) | +0.0004 | +0.0007 | -0.0003 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q4 | -0.0055 | -0.0067 | +0.0012 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q8 | -0.0015 | -0.0014 | -0.0001 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q12 | -0.0019 | -0.0023 | +0.0004 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q64 | -0.0010 | -0.0001 | -0.0009 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q128 | -0.0004 | -0.0004 | -0.0001 |  |
| pqk_cv minus rbf_cv | medsiglip-448-v2 | q256 | +0.0025 | +0.0025 | -0.0000 |  |
| pqk_cv minus rbf_cv | rad-dino | small(4,8,12) | -0.0018 | -0.0019 | +0.0001 |  |
| pqk_cv minus rbf_cv | rad-dino | large(64,128,256) | +0.0011 | +0.0011 | +0.0000 |  |
| pqk_cv minus rbf_cv | rad-dino | q4 | -0.0022 | -0.0023 | +0.0001 |  |
| pqk_cv minus rbf_cv | rad-dino | q8 | -0.0016 | -0.0015 | -0.0001 |  |
| pqk_cv minus rbf_cv | rad-dino | q12 | -0.0015 | -0.0019 | +0.0004 |  |
| pqk_cv minus rbf_cv | rad-dino | q64 | -0.0005 | +0.0001 | -0.0005 |  |
| pqk_cv minus rbf_cv | rad-dino | q128 | +0.0010 | +0.0009 | +0.0001 |  |
| pqk_cv minus rbf_cv | rad-dino | q256 | +0.0029 | +0.0024 | +0.0004 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | +0.0001 | +0.0001 | -0.0000 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | large(64,128,256) | +0.0008 | +0.0010 | -0.0002 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q4 | +0.0007 | +0.0006 | +0.0001 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q8 | -0.0002 | -0.0002 | +0.0000 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q12 | -0.0002 | +0.0000 | -0.0002 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q64 | -0.0013 | +0.0003 | -0.0015 | yes |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q128 | +0.0000 | -0.0000 | +0.0001 |  |
| fid_cv minus rbf_cv | medsiglip-448-v2 | q256 | +0.0037 | +0.0028 | +0.0008 |  |
| fid_cv minus rbf_cv | rad-dino | small(4,8,12) | +0.0006 | +0.0005 | +0.0001 |  |
| fid_cv minus rbf_cv | rad-dino | large(64,128,256) | +0.0004 | +0.0005 | -0.0000 |  |
| fid_cv minus rbf_cv | rad-dino | q4 | +0.0006 | +0.0006 | -0.0000 |  |
| fid_cv minus rbf_cv | rad-dino | q8 | -0.0001 | -0.0002 | +0.0001 |  |
| fid_cv minus rbf_cv | rad-dino | q12 | +0.0013 | +0.0012 | +0.0001 |  |
| fid_cv minus rbf_cv | rad-dino | q64 | -0.0014 | -0.0009 | -0.0005 |  |
| fid_cv minus rbf_cv | rad-dino | q128 | +0.0007 | +0.0008 | -0.0000 |  |
| fid_cv minus rbf_cv | rad-dino | q256 | +0.0020 | +0.0016 | +0.0004 |  |
