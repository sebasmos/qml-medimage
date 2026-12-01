# B29a summary: degenerate kernels at 64 to 256 qubits (reading of RUNBOOK row B29a applied mechanically)

**Part 1.** Runs kept (near-zero share under 0.5 for `fid_cv`, `fid_exp`, `pqk_rule`): 120 of 120 (1.000).

| encoder | contrast | mean, all runs | mean, kept runs | change |
|---|---|---|---|---|
| medsiglip-448-v2 | HB_cv_select minus bar_cvsel | -0.0012 | -0.0012 | +0.0000 |
| rad-dino | HB_cv_select minus bar_cvsel | +0.0013 | +0.0013 | +0.0000 |
| medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | -0.0012 | -0.0012 | +0.0000 |
| rad-dino | HB_cv_select minus C7t_cv_select | +0.0021 | +0.0021 | +0.0000 |
| medsiglip-448-v2 | HB_alignf minus C7t_alignf | +0.0022 | +0.0022 | +0.0000 |
| rad-dino | HB_alignf minus C7t_alignf | +0.0018 | +0.0018 | +0.0000 |
| medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | +0.0017 | +0.0017 | +0.0000 |
| rad-dino | HB_cka_select minus C7t_cka_select | +0.0016 | +0.0016 | +0.0000 |
| medsiglip-448-v2 | pqk_cv minus rbf_cv | +0.0007 | +0.0007 | +0.0000 |
| rad-dino | pqk_cv minus rbf_cv | +0.0011 | +0.0011 | +0.0000 |
| medsiglip-448-v2 | fid_cv minus rbf_cv | +0.0010 | +0.0010 | +0.0000 |
| rad-dino | fid_cv minus rbf_cv | +0.0005 | +0.0005 | +0.0000 |
| medsiglip-448-v2 | HB_alignf minus C7t_alignf | +0.0022 | +0.0022 | +0.0000 |
| rad-dino | HB_alignf minus C7t_alignf | +0.0018 | +0.0018 | +0.0000 |

Part 1: **robust** (every change at most 0.001 and sign kept).

**Part 2** (members with a near-zero share of 0.5 or more removed from every set before the rules): runs 120 of 120.
Set evaluations with at least one member removed: 930 of 1560; members removed: 1130 of 11160.

| encoder | contrast | stored | members removed | change |
|---|---|---|---|---|
| medsiglip-448-v2 | HB_avg minus C7_avg | -0.0002 | +0.0000 | +0.0003 |
| rad-dino | HB_avg minus C7_avg | +0.0019 | +0.0019 | +0.0000 |
| medsiglip-448-v2 | H7_avg minus C7_avg | -0.0009 | -0.0012 | -0.0003 |
| rad-dino | H7_avg minus C7_avg | +0.0024 | +0.0021 | -0.0003 |
| medsiglip-448-v2 | HB_avg minus C7t_avg | +0.0003 | +0.0005 | +0.0002 |
| rad-dino | HB_avg minus C7t_avg | +0.0016 | +0.0016 | +0.0000 |
| medsiglip-448-v2 | HB_cka_select minus C7_cka_select | +0.0016 | +0.0016 | +0.0000 |
| rad-dino | HB_cka_select minus C7_cka_select | +0.0017 | +0.0017 | +0.0000 |
| medsiglip-448-v2 | H7_cka_select minus C7_cka_select | +0.0019 | +0.0019 | +0.0000 |
| rad-dino | H7_cka_select minus C7_cka_select | +0.0017 | +0.0017 | +0.0000 |
| medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | +0.0017 | +0.0017 | +0.0000 |
| rad-dino | HB_cka_select minus C7t_cka_select | +0.0016 | +0.0016 | +0.0000 |
| medsiglip-448-v2 | HB_cv_select minus C7_cv_select | -0.0009 | -0.0009 | +0.0000 |
| rad-dino | HB_cv_select minus C7_cv_select | +0.0024 | +0.0024 | +0.0000 |
| medsiglip-448-v2 | H7_cv_select minus C7_cv_select | -0.0012 | -0.0012 | +0.0000 |
| rad-dino | H7_cv_select minus C7_cv_select | +0.0022 | +0.0022 | +0.0000 |
| medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | -0.0012 | -0.0012 | +0.0000 |
| rad-dino | HB_cv_select minus C7t_cv_select | +0.0021 | +0.0021 | +0.0000 |
| medsiglip-448-v2 | HB_alignf minus C7_alignf | +0.0021 | +0.0017 | -0.0004 |
| rad-dino | HB_alignf minus C7_alignf | +0.0015 | +0.0015 | +0.0000 |
| medsiglip-448-v2 | H7_alignf minus C7_alignf | +0.0024 | +0.0015 | -0.0010 |
| rad-dino | H7_alignf minus C7_alignf | +0.0015 | +0.0016 | +0.0000 |
| medsiglip-448-v2 | HB_alignf minus C7t_alignf | +0.0022 | +0.0018 | -0.0004 |
| rad-dino | HB_alignf minus C7t_alignf | +0.0018 | +0.0018 | +0.0000 |

Part 2: **robust** (every change at most 0.001).
