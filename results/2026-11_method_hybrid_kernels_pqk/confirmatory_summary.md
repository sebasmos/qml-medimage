# Follow-up A: confirmatory result (seeds 10 to 19) and 20-seed view

Bar method per cell and the three candidates per stage were fixed from seeds 0 to 9 (`prereg_confirmatory.json`). Test statistic: per encoder, the per-seed mean over the three q cells of (candidate minus bar), two-sided exact paired sign-flip over the seeds, Holm over the 6 tests of the stage; equivalence read from the 90 percent bootstrap CI.

## stage1: candidates Q8_cv_select, H_cv_select, H_cka_weight

### confirmatory, seeds 10-19

| candidate | encoder | mean delta F1 | 90% CI | wins | p (exact sign-flip) | Holm p | CI inside +-0.01 | inside +-0.02 |
|---|---|---|---|---|---|---|---|---|
| Q8_cv_select | medsiglip-448-v2 | -0.0062 | [-0.0111, -0.0014] | 3/10 | 0.0801 | 0.320 | no | yes |
| Q8_cv_select | rad-dino | +0.0094 | [+0.0055, +0.0134] | 9/10 | 0.0039 | 0.023 | no | yes |
| H_cv_select | medsiglip-448-v2 | -0.0043 | [-0.0093, +0.0010] | 3/10 | 0.2246 | 0.449 | yes | yes |
| H_cv_select | rad-dino | +0.0079 | [+0.0032, +0.0123] | 9/10 | 0.0254 | 0.127 | no | yes |
| H_cka_weight | medsiglip-448-v2 | -0.0069 | [-0.0123, -0.0013] | 2/10 | 0.0840 | 0.320 | no | yes |
| H_cka_weight | rad-dino | +0.0041 | [-0.0017, +0.0098] | 6/10 | 0.2891 | 0.449 | yes | yes |

### exploratory, all 20 seeds

| candidate | encoder | mean delta F1 | 90% CI | wins | p (exact sign-flip) | Holm p | CI inside +-0.01 | inside +-0.02 |
|---|---|---|---|---|---|---|---|---|
| Q8_cv_select | medsiglip-448-v2 | -0.0079 | [-0.0112, -0.0047] | 3/20 | 0.0012 | 0.007 | no | yes |
| Q8_cv_select | rad-dino | +0.0060 | [+0.0031, +0.0090] | 16/20 | 0.0038 | 0.019 | yes | yes |
| H_cv_select | medsiglip-448-v2 | -0.0062 | [-0.0102, -0.0023] | 5/20 | 0.0184 | 0.055 | no | yes |
| H_cv_select | rad-dino | +0.0041 | [+0.0005, +0.0077] | 14/20 | 0.0848 | 0.170 | yes | yes |
| H_cka_weight | medsiglip-448-v2 | -0.0090 | [-0.0137, -0.0041] | 3/20 | 0.0076 | 0.030 | no | yes |
| H_cka_weight | rad-dino | +0.0027 | [-0.0008, +0.0062] | 12/20 | 0.2409 | 0.241 | yes | yes |

### AUC (all 20 seeds; same bar methods, so the bar is the best-F1 classical method, not the best-AUC one)

| candidate | encoder | mean delta AUC | 90% CI | wins |
|---|---|---|---|---|
| Q8_cv_select | medsiglip-448-v2 | -0.0062 | [-0.0088, -0.0037] | 6/20 |
| Q8_cv_select | rad-dino | +0.0018 | [-0.0003, +0.0038] | 14/20 |
| H_cv_select | medsiglip-448-v2 | -0.0040 | [-0.0059, -0.0023] | 5/20 |
| H_cv_select | rad-dino | +0.0016 | [-0.0009, +0.0040] | 12/20 |
| H_cka_weight | medsiglip-448-v2 | -0.0098 | [-0.0145, -0.0053] | 4/20 |
| H_cka_weight | rad-dino | -0.0031 | [-0.0051, -0.0011] | 7/20 |

## stage2: candidates H7_cv_select, pqk_rule_cv, H7_cka_select

### confirmatory, seeds 10-19

| candidate | encoder | mean delta F1 | 90% CI | wins | p (exact sign-flip) | Holm p | CI inside +-0.01 | inside +-0.02 |
|---|---|---|---|---|---|---|---|---|
| H7_cv_select | medsiglip-448-v2 | -0.0005 | [-0.0053, +0.0042] | 5/10 | 0.8613 | 1.000 | yes | yes |
| H7_cv_select | rad-dino | +0.0045 | [-0.0025, +0.0117] | 6/10 | 0.3359 | 1.000 | no | yes |
| pqk_rule_cv | medsiglip-448-v2 | +0.0041 | [+0.0001, +0.0080] | 6/10 | 0.1348 | 0.809 | yes | yes |
| pqk_rule_cv | rad-dino | +0.0046 | [-0.0048, +0.0145] | 5/10 | 0.4629 | 1.000 | no | yes |
| H7_cka_select | medsiglip-448-v2 | +0.0032 | [-0.0015, +0.0084] | 6/10 | 0.3906 | 1.000 | yes | yes |
| H7_cka_select | rad-dino | +0.0050 | [-0.0033, +0.0135] | 6/10 | 0.3457 | 1.000 | no | yes |

### exploratory, all 20 seeds

| candidate | encoder | mean delta F1 | 90% CI | wins | p (exact sign-flip) | Holm p | CI inside +-0.01 | inside +-0.02 |
|---|---|---|---|---|---|---|---|---|
| H7_cv_select | medsiglip-448-v2 | -0.0044 | [-0.0074, -0.0013] | 5/20 | 0.0343 | 0.206 | yes | yes |
| H7_cv_select | rad-dino | +0.0021 | [-0.0017, +0.0063] | 12/20 | 0.4166 | 1.000 | yes | yes |
| pqk_rule_cv | medsiglip-448-v2 | -0.0027 | [-0.0085, +0.0027] | 8/20 | 0.4482 | 1.000 | yes | yes |
| pqk_rule_cv | rad-dino | +0.0015 | [-0.0040, +0.0073] | 8/20 | 0.6802 | 1.000 | yes | yes |
| H7_cka_select | medsiglip-448-v2 | -0.0050 | [-0.0100, +0.0001] | 8/20 | 0.1317 | 0.658 | no | yes |
| H7_cka_select | rad-dino | +0.0003 | [-0.0048, +0.0056] | 8/20 | 0.9196 | 1.000 | yes | yes |

### AUC (all 20 seeds; same bar methods, so the bar is the best-F1 classical method, not the best-AUC one)

| candidate | encoder | mean delta AUC | 90% CI | wins |
|---|---|---|---|---|
| H7_cv_select | medsiglip-448-v2 | -0.0001 | [-0.0019, +0.0018] | 11/20 |
| H7_cv_select | rad-dino | -0.0000 | [-0.0014, +0.0014] | 9/20 |
| pqk_rule_cv | medsiglip-448-v2 | +0.0002 | [-0.0023, +0.0026] | 11/20 |
| pqk_rule_cv | rad-dino | +0.0006 | [-0.0018, +0.0029] | 11/20 |
| H7_cka_select | medsiglip-448-v2 | +0.0001 | [-0.0028, +0.0030] | 9/20 |
| H7_cka_select | rad-dino | +0.0020 | [-0.0001, +0.0040] | 14/20 |
