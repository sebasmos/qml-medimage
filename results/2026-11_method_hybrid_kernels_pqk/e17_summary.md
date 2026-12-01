# E17 summary: equivalence tests, margin 0.005 AUC (reading of RUNBOOK row E17)

Primary interval: 90 percent clustered interval (scores store, 240 of 240 runs); contrasts without a store entry (the `bar_cvsel` one) use the 90 percent t-interval.

**Reading: equivalent 21, different 0, inconclusive 3 of 24 contrasts.** Equivalent by the t-interval over seeds of parts_b: 20 of 24.

| encoder | regime | contrast | mean | primary | 90% interval | class | t 90% | TOST p (Holm) |
|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | small(4,8,12) | HB_cv_select minus bar_cvsel | -0.0005 | t (no store) | [-0.0029, +0.0020] | equivalent | equivalent | 0.029 |
| medsiglip-448-v2 | small(4,8,12) | HB_cv_select minus C7t_cv_select | -0.0006 | cluster | [-0.0022, +0.0009] | equivalent | equivalent | 0.018 |
| medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | +0.0007 | cluster | [-0.0018, +0.0032] | equivalent | equivalent | 0.015 |
| medsiglip-448-v2 | small(4,8,12) | HB_cka_select minus C7t_cka_select | +0.0034 | cluster | [+0.0012, +0.0055] | inconclusive | other | 0.316 |
| medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | -0.0035 | cluster | [-0.0054, -0.0016] | inconclusive | other | 0.327 |
| medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | +0.0001 | cluster | [-0.0007, +0.0010] | equivalent | equivalent | 0.000 |
| medsiglip-448-v2 | large(64,128,256) | HB_cv_select minus bar_cvsel | -0.0012 | t (no store) | [-0.0029, +0.0004] | equivalent | equivalent | 0.008 |
| medsiglip-448-v2 | large(64,128,256) | HB_cv_select minus C7t_cv_select | -0.0012 | cluster | [-0.0030, +0.0006] | equivalent | equivalent | 0.015 |
| medsiglip-448-v2 | large(64,128,256) | HB_alignf minus C7t_alignf | +0.0022 | cluster | [+0.0002, +0.0041] | equivalent | equivalent | 0.065 |
| medsiglip-448-v2 | large(64,128,256) | HB_cka_select minus C7t_cka_select | +0.0017 | cluster | [-0.0004, +0.0037] | equivalent | equivalent | 0.018 |
| medsiglip-448-v2 | large(64,128,256) | pqk_cv minus rbf_cv | +0.0007 | cluster | [-0.0011, +0.0025] | equivalent | equivalent | 0.003 |
| medsiglip-448-v2 | large(64,128,256) | fid_cv minus rbf_cv | +0.0010 | cluster | [-0.0001, +0.0021] | equivalent | equivalent | 0.000 |
| rad-dino | small(4,8,12) | HB_cv_select minus bar_cvsel | -0.0021 | t (no store) | [-0.0041, -0.0002] | equivalent | equivalent | 0.075 |
| rad-dino | small(4,8,12) | HB_cv_select minus C7t_cv_select | -0.0017 | cluster | [-0.0031, -0.0005] | equivalent | equivalent | 0.020 |
| rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | +0.0034 | cluster | [+0.0008, +0.0058] | inconclusive | other | 0.327 |
| rad-dino | small(4,8,12) | HB_cka_select minus C7t_cka_select | -0.0004 | cluster | [-0.0020, +0.0012] | equivalent | equivalent | 0.000 |
| rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | -0.0019 | cluster | [-0.0039, +0.0001] | equivalent | equivalent | 0.086 |
| rad-dino | small(4,8,12) | fid_cv minus rbf_cv | +0.0005 | cluster | [-0.0005, +0.0015] | equivalent | equivalent | 0.000 |
| rad-dino | large(64,128,256) | HB_cv_select minus bar_cvsel | +0.0013 | t (no store) | [-0.0010, +0.0037] | equivalent | equivalent | 0.065 |
| rad-dino | large(64,128,256) | HB_cv_select minus C7t_cv_select | +0.0021 | cluster | [+0.0004, +0.0037] | equivalent | other | 0.208 |
| rad-dino | large(64,128,256) | HB_alignf minus C7t_alignf | +0.0018 | cluster | [-0.0004, +0.0039] | equivalent | equivalent | 0.107 |
| rad-dino | large(64,128,256) | HB_cka_select minus C7t_cka_select | +0.0016 | cluster | [-0.0004, +0.0036] | equivalent | equivalent | 0.106 |
| rad-dino | large(64,128,256) | pqk_cv minus rbf_cv | +0.0011 | cluster | [-0.0006, +0.0028] | equivalent | equivalent | 0.065 |
| rad-dino | large(64,128,256) | fid_cv minus rbf_cv | +0.0005 | cluster | [-0.0005, +0.0014] | equivalent | equivalent | 0.000 |
