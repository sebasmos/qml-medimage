# B30a summary: set contrasts with C chosen by cross-validation (reading of RUNBOOK row B30a applied mechanically)

Runs: 120 of 120. Validity: C = 1 columns against the stored values, largest absolute AUC difference 0.00e+00 (valid).

**Reading: the set comparisons are not robust to the choice of C** (every shift at most 0.002 and no sign flip above 0.001). Moved: medsiglip-448-v2 HB_avg minus C7t_avg: -0.0010 to -0.0032; medsiglip-448-v2 HB_avg minus C7_avg: -0.0010 to -0.0032; medsiglip-448-v2 HB_cka_select minus C7t_cka_select: +0.0044 to +0.0015; medsiglip-448-v2 HB_cka_select minus C7_cka_select: +0.0044 to +0.0015; medsiglip-448-v2 HB_alignf minus C7t_alignf: +0.0018 to -0.0000; medsiglip-448-v2 H7_alignf minus C7_alignf: +0.0011 to -0.0014; medsiglip-448-v2 HB_alignf minus C7_alignf: +0.0016 to -0.0005.

| encoder | contrast | C = 1 | C by CV | shift |
|---|---|---|---|---|
| medsiglip-448-v2 | HB_avg minus C7t_avg | -0.0010 | -0.0032 | -0.0022 |
| rad-dino | HB_avg minus C7t_avg | +0.0004 | -0.0003 | -0.0007 |
| medsiglip-448-v2 | H7_avg minus C7_avg | -0.0040 | -0.0050 | -0.0010 |
| rad-dino | H7_avg minus C7_avg | -0.0004 | -0.0015 | -0.0011 |
| medsiglip-448-v2 | HB_avg minus C7_avg | -0.0010 | -0.0032 | -0.0022 |
| rad-dino | HB_avg minus C7_avg | +0.0004 | -0.0003 | -0.0007 |
| medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | +0.0044 | +0.0015 | -0.0029 |
| rad-dino | HB_cka_select minus C7t_cka_select | -0.0003 | +0.0001 | +0.0004 |
| medsiglip-448-v2 | H7_cka_select minus C7_cka_select | +0.0005 | -0.0001 | -0.0006 |
| rad-dino | H7_cka_select minus C7_cka_select | -0.0008 | -0.0009 | -0.0001 |
| medsiglip-448-v2 | HB_cka_select minus C7_cka_select | +0.0044 | +0.0015 | -0.0029 |
| rad-dino | HB_cka_select minus C7_cka_select | -0.0004 | -0.0000 | +0.0004 |
| medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | +0.0001 | +0.0002 | +0.0001 |
| rad-dino | HB_cv_select minus C7t_cv_select | -0.0004 | -0.0004 | +0.0001 |
| medsiglip-448-v2 | H7_cv_select minus C7_cv_select | +0.0013 | +0.0007 | -0.0006 |
| rad-dino | H7_cv_select minus C7_cv_select | +0.0007 | +0.0006 | -0.0001 |
| medsiglip-448-v2 | HB_cv_select minus C7_cv_select | +0.0007 | +0.0008 | +0.0001 |
| rad-dino | HB_cv_select minus C7_cv_select | -0.0003 | -0.0005 | -0.0002 |
| medsiglip-448-v2 | HB_alignf minus C7t_alignf | +0.0018 | -0.0000 | -0.0019 |
| rad-dino | HB_alignf minus C7t_alignf | +0.0017 | +0.0005 | -0.0012 |
| medsiglip-448-v2 | H7_alignf minus C7_alignf | +0.0011 | -0.0014 | -0.0025 |
| rad-dino | H7_alignf minus C7_alignf | +0.0005 | -0.0003 | -0.0008 |
| medsiglip-448-v2 | HB_alignf minus C7_alignf | +0.0016 | -0.0005 | -0.0022 |
| rad-dino | HB_alignf minus C7_alignf | +0.0010 | +0.0005 | -0.0005 |
