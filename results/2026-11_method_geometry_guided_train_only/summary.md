# Method S2: geometry-guided kernel design, summary

## Mean test F1 per (encoder, q)

| encoder | q | n seeds | rule_A | rule_B | rule_C | qsvm_bal_beta1 | linear_bal | rbf_cv_bal | random_pick | oracle | null_B | null_C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 10 | 0.509 | 0.500 | 0.503 | 0.506 | 0.512 | 0.501 | 0.496 | 0.536 | 0.509 | 0.474 |
| medsiglip-448-v2 | 6 | 10 | 0.517 | 0.514 | 0.510 | 0.515 | 0.520 | 0.515 | 0.504 | 0.545 | 0.517 | 0.450 |
| medsiglip-448-v2 | 8 | 10 | 0.522 | 0.526 | 0.520 | 0.522 | 0.526 | 0.530 | 0.504 | 0.554 | 0.522 | 0.442 |
| medsiglip-448-v2 | 11 | 10 | 0.552 | 0.550 | 0.553 | 0.549 | 0.561 | 0.561 | 0.502 | 0.584 | 0.552 | 0.344 |
| medsiglip-448-v2 | 16 | 10 | 0.562 | 0.562 | 0.565 | 0.546 | 0.563 | 0.567 | 0.468 | 0.591 | 0.562 | 0.289 |
| rad-dino | 4 | 10 | 0.517 | 0.524 | 0.529 | 0.522 | 0.513 | 0.526 | 0.519 | 0.552 | 0.517 | 0.514 |
| rad-dino | 6 | 10 | 0.514 | 0.529 | 0.523 | 0.532 | 0.524 | 0.533 | 0.519 | 0.557 | 0.517 | 0.492 |
| rad-dino | 8 | 10 | 0.526 | 0.529 | 0.532 | 0.539 | 0.524 | 0.531 | 0.516 | 0.567 | 0.525 | 0.436 |
| rad-dino | 11 | 10 | 0.534 | 0.532 | 0.533 | 0.545 | 0.527 | 0.543 | 0.491 | 0.574 | 0.534 | 0.322 |
| rad-dino | 16 | 10 | 0.538 | 0.541 | 0.550 | 0.556 | 0.549 | 0.558 | 0.475 | 0.587 | 0.538 | 0.251 |

## Mean over all cells

| rule_A | rule_B | rule_C | qsvm_bal_beta1 | linear_bal | rbf_cv_bal | random_pick | oracle | null_B | null_C |
|---|---|---|---|---|---|---|---|---|---|
| 0.5291 | 0.5308 | 0.5319 | 0.5333 | 0.5318 | 0.5366 | 0.4993 | 0.5646 | 0.5294 | 0.4015 |

- medsiglip-448-v2: rule_A=0.5325, rule_B=0.5304, rule_C=0.5304, qsvm_bal_beta1=0.5278, linear_bal=0.5363, rbf_cv_bal=0.5348, random_pick=0.4946, oracle=0.5618, null_B=0.5326, null_C=0.4001
- rad-dino: rule_A=0.5256, rule_B=0.5312, rule_C=0.5335, qsvm_bal_beta1=0.5388, linear_bal=0.5273, rbf_cv_bal=0.5383, random_pick=0.5039, oracle=0.5674, null_B=0.5262, null_C=0.4029

## Cells where a rule differs from a baseline (sign-flip two-sided p < 0.05)

| encoder | q | method | baseline | delta | wins/ties/losses | p two-sided | CI95 |
|---|---|---|---|---|---|---|---|
| rad-dino | 16 | rule_A | linear_bal | -0.0106 | 2/0/8 | 0.0273 | [-0.0182, -0.0032] |
| medsiglip-448-v2 | 4 | rule_A | null_C | +0.0346 | 9/0/1 | 0.0078 | [+0.0181, +0.0506] |
| medsiglip-448-v2 | 6 | rule_A | null_C | +0.0668 | 9/0/1 | 0.0039 | [+0.0400, +0.0928] |
| medsiglip-448-v2 | 8 | rule_A | null_C | +0.0801 | 8/0/2 | 0.0078 | [+0.0426, +0.1167] |
| medsiglip-448-v2 | 11 | rule_A | null_C | +0.2077 | 10/0/0 | 0.0020 | [+0.1386, +0.2704] |
| medsiglip-448-v2 | 16 | rule_A | null_C | +0.2727 | 10/0/0 | 0.0020 | [+0.1975, +0.3427] |
| rad-dino | 8 | rule_A | null_C | +0.0901 | 10/0/0 | 0.0020 | [+0.0620, +0.1152] |
| rad-dino | 11 | rule_A | null_C | +0.2121 | 10/0/0 | 0.0020 | [+0.1563, +0.2682] |
| rad-dino | 16 | rule_A | null_C | +0.2869 | 10/0/0 | 0.0020 | [+0.2167, +0.3549] |
| rad-dino | 6 | rule_A | qsvm_bal_beta1 | -0.0180 | 1/1/8 | 0.0234 | [-0.0312, -0.0057] |
| medsiglip-448-v2 | 6 | rule_A | random_pick | +0.0129 | 8/0/2 | 0.0410 | [+0.0031, +0.0223] |
| medsiglip-448-v2 | 8 | rule_A | random_pick | +0.0189 | 7/0/3 | 0.0449 | [+0.0051, +0.0327] |
| medsiglip-448-v2 | 11 | rule_A | random_pick | +0.0504 | 10/0/0 | 0.0020 | [+0.0377, +0.0637] |
| medsiglip-448-v2 | 16 | rule_A | random_pick | +0.0939 | 10/0/0 | 0.0020 | [+0.0843, +0.1041] |
| rad-dino | 11 | rule_A | random_pick | +0.0427 | 10/0/0 | 0.0020 | [+0.0341, +0.0521] |
| rad-dino | 16 | rule_A | random_pick | +0.0636 | 10/0/0 | 0.0020 | [+0.0539, +0.0725] |
| rad-dino | 16 | rule_A | rbf_cv_bal | -0.0195 | 1/0/9 | 0.0234 | [-0.0309, -0.0072] |
| rad-dino | 6 | rule_B | null_B | +0.0120 | 6/3/1 | 0.0469 | [+0.0038, +0.0206] |
| medsiglip-448-v2 | 6 | rule_B | null_C | +0.0636 | 10/0/0 | 0.0020 | [+0.0404, +0.0885] |
| medsiglip-448-v2 | 8 | rule_B | null_C | +0.0837 | 9/0/1 | 0.0059 | [+0.0469, +0.1192] |
| medsiglip-448-v2 | 11 | rule_B | null_C | +0.2060 | 10/0/0 | 0.0020 | [+0.1395, +0.2687] |
| medsiglip-448-v2 | 16 | rule_B | null_C | +0.2727 | 10/0/0 | 0.0020 | [+0.1975, +0.3427] |
| rad-dino | 6 | rule_B | null_C | +0.0371 | 9/0/1 | 0.0039 | [+0.0177, +0.0577] |
| rad-dino | 8 | rule_B | null_C | +0.0938 | 10/0/0 | 0.0020 | [+0.0657, +0.1186] |
| rad-dino | 11 | rule_B | null_C | +0.2102 | 10/0/0 | 0.0020 | [+0.1544, +0.2663] |
| rad-dino | 16 | rule_B | null_C | +0.2901 | 10/0/0 | 0.0020 | [+0.2180, +0.3608] |
| medsiglip-448-v2 | 8 | rule_B | random_pick | +0.0225 | 9/0/1 | 0.0059 | [+0.0125, +0.0324] |
| medsiglip-448-v2 | 11 | rule_B | random_pick | +0.0488 | 10/0/0 | 0.0020 | [+0.0375, +0.0599] |
| medsiglip-448-v2 | 16 | rule_B | random_pick | +0.0939 | 10/0/0 | 0.0020 | [+0.0843, +0.1041] |
| rad-dino | 8 | rule_B | random_pick | +0.0135 | 7/0/3 | 0.0312 | [+0.0042, +0.0240] |
| rad-dino | 11 | rule_B | random_pick | +0.0407 | 10/0/0 | 0.0020 | [+0.0318, +0.0509] |
| rad-dino | 16 | rule_B | random_pick | +0.0668 | 10/0/0 | 0.0020 | [+0.0575, +0.0748] |
| rad-dino | 16 | rule_B | rbf_cv_bal | -0.0162 | 2/0/8 | 0.0469 | [-0.0286, -0.0039] |
| medsiglip-448-v2 | 4 | rule_C | null_C | +0.0287 | 9/0/1 | 0.0098 | [+0.0129, +0.0466] |
| medsiglip-448-v2 | 6 | rule_C | null_C | +0.0599 | 8/0/2 | 0.0078 | [+0.0353, +0.0828] |
| medsiglip-448-v2 | 8 | rule_C | null_C | +0.0779 | 9/0/1 | 0.0059 | [+0.0418, +0.1130] |
| medsiglip-448-v2 | 11 | rule_C | null_C | +0.2087 | 10/0/0 | 0.0020 | [+0.1427, +0.2678] |
| medsiglip-448-v2 | 16 | rule_C | null_C | +0.2760 | 10/0/0 | 0.0020 | [+0.2003, +0.3479] |
| rad-dino | 6 | rule_C | null_C | +0.0315 | 8/0/2 | 0.0098 | [+0.0157, +0.0461] |
| rad-dino | 8 | rule_C | null_C | +0.0965 | 10/0/0 | 0.0020 | [+0.0763, +0.1147] |
| rad-dino | 11 | rule_C | null_C | +0.2107 | 10/0/0 | 0.0020 | [+0.1577, +0.2629] |
| rad-dino | 16 | rule_C | null_C | +0.2991 | 10/0/0 | 0.0020 | [+0.2327, +0.3618] |
| medsiglip-448-v2 | 8 | rule_C | random_pick | +0.0167 | 8/0/2 | 0.0137 | [+0.0075, +0.0248] |
| medsiglip-448-v2 | 11 | rule_C | random_pick | +0.0515 | 10/0/0 | 0.0020 | [+0.0426, +0.0601] |
| medsiglip-448-v2 | 16 | rule_C | random_pick | +0.0972 | 10/0/0 | 0.0020 | [+0.0867, +0.1073] |
| rad-dino | 8 | rule_C | random_pick | +0.0161 | 8/0/2 | 0.0117 | [+0.0079, +0.0242] |
| rad-dino | 11 | rule_C | random_pick | +0.0412 | 10/0/0 | 0.0020 | [+0.0325, +0.0509] |
| rad-dino | 16 | rule_C | random_pick | +0.0758 | 10/0/0 | 0.0020 | [+0.0640, +0.0876] |

Number of (cell, rule, baseline) tests: 180; with p < 0.05 two-sided: 48 (expected by chance at 5 %: 9.0). No multiplicity correction.

## Selected family (share of cells x seeds)

| rule | bsp | hwe | proj | zz | fallback share |
|---|---|---|---|---|---|
| A | 0.95 | 0.00 | 0.01 | 0.04 | 0.00 |
| B | 0.62 | 0.19 | 0.00 | 0.19 | 0.00 |
| C | 0.61 | 0.06 | 0.24 | 0.09 | 0.00 |

## Selected kernel (top 8 per rule)

- rule A: bsp_r1_b0.125 (95), zz_r3_b1 (1), zz_r1_b1 (1), zz_r3_b0.5 (1), proj_r1_b0.125 (1), zz_r3_b0.25 (1)
- rule B: bsp_r1_b0.125 (44), hwe_r2_b0.5 (12), zz_r1_b0.125 (10), bsp_r1_b0.5 (10), bsp_r3_b0.5 (6), hwe_r1_b0.125 (6), zz_r2_b0.125 (6), bsp_r1_b1 (2)
- rule C: proj_r1_b0.125 (13), bsp_r1_b0.5 (13), bsp_r3_b0.5 (12), bsp_r1_b0.125 (11), bsp_r3_b0.25 (9), bsp_r3_b0.125 (8), bsp_r1_b1 (7), zz_r2_b0.125 (7)

## Geometry of the selected kernel (means)

| rule | g(RBF->Q) | s_Q | s_Q/s_RBF | ratio r | eff rank |
|---|---|---|---|---|---|
| A | 2.59 | 2.18 | 0.732 | 0.227 | 3.1 |
| B | 2.19 | 1.91 | 0.597 | 0.407 | 3.0 |
| C | 1.86 | 2.37 | 0.730 | 0.477 | 12.6 |
| oracle | 1.76 | 3.10 | 0.969 | 0.434 | 52.5 |

## Gap closed between random pick and oracle (cell means)

- rule_A: mean over cells 0.347 (random_pick = 0, oracle = 1)
- rule_B: mean over cells 0.393 (random_pick = 0, oracle = 1)
- rule_C: mean over cells 0.400 (random_pick = 0, oracle = 1)
- null_B: mean over cells 0.356 (random_pick = 0, oracle = 1)
- null_C: mean over cells -1.291 (random_pick = 0, oracle = 1)

## Collapse rate (share of runs with no positive prediction or F1 = 0)

- linear_bal: 0.000
- null_B: 0.000
- null_C: 0.092
- oracle: 0.000
- qsvm_bal_beta1: 0.000
- random_pick: 0.020
- rbf_bal: 0.000
- rbf_cv_bal: 0.000
- rule_A: 0.000
- rule_B: 0.000
- rule_C: 0.000
