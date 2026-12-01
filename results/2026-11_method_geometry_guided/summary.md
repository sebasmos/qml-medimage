# Method S2: geometry-guided kernel design, summary

## Mean test F1 per (encoder, q)

| encoder | q | n seeds | rule_A | rule_B | rule_C | qsvm_bal_beta1 | linear_bal | rbf_cv_bal | random_pick | oracle | null_B | null_C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 10 | 0.509 | 0.499 | 0.502 | 0.506 | 0.512 | 0.499 | 0.495 | 0.535 | 0.509 | 0.476 |
| medsiglip-448-v2 | 6 | 10 | 0.518 | 0.514 | 0.513 | 0.517 | 0.520 | 0.513 | 0.505 | 0.545 | 0.518 | 0.446 |
| medsiglip-448-v2 | 8 | 10 | 0.522 | 0.525 | 0.520 | 0.523 | 0.526 | 0.530 | 0.504 | 0.553 | 0.522 | 0.432 |
| medsiglip-448-v2 | 11 | 10 | 0.551 | 0.550 | 0.552 | 0.549 | 0.561 | 0.561 | 0.502 | 0.583 | 0.551 | 0.335 |
| medsiglip-448-v2 | 16 | 5 | 0.565 | 0.565 | 0.566 | 0.542 | 0.573 | 0.569 | 0.469 | 0.593 | 0.565 | 0.280 |
| rad-dino | 4 | 10 | 0.517 | 0.524 | 0.529 | 0.522 | 0.513 | 0.529 | 0.519 | 0.552 | 0.517 | 0.514 |
| rad-dino | 6 | 10 | 0.514 | 0.529 | 0.524 | 0.532 | 0.524 | 0.532 | 0.519 | 0.558 | 0.517 | 0.488 |
| rad-dino | 8 | 10 | 0.523 | 0.529 | 0.531 | 0.539 | 0.525 | 0.530 | 0.516 | 0.566 | 0.523 | 0.439 |
| rad-dino | 11 | 10 | 0.533 | 0.532 | 0.533 | 0.544 | 0.527 | 0.544 | 0.491 | 0.574 | 0.533 | 0.334 |
| rad-dino | 16 | 5 | 0.550 | 0.550 | 0.546 | 0.547 | 0.566 | 0.566 | 0.478 | 0.585 | 0.550 | 0.209 |

## Mean over all cells

| rule_A | rule_B | rule_C | qsvm_bal_beta1 | linear_bal | rbf_cv_bal | random_pick | oracle | null_B | null_C |
|---|---|---|---|---|---|---|---|---|---|
| 0.5301 | 0.5318 | 0.5316 | 0.5321 | 0.5345 | 0.5373 | 0.4995 | 0.5643 | 0.5304 | 0.3953 |

- medsiglip-448-v2: rule_A=0.5329, rule_B=0.5307, rule_C=0.5306, qsvm_bal_beta1=0.5274, linear_bal=0.5382, rbf_cv_bal=0.5344, random_pick=0.4947, oracle=0.5619, null_B=0.5329, null_C=0.3936
- rad-dino: rule_A=0.5273, rule_B=0.5328, rule_C=0.5326, qsvm_bal_beta1=0.5367, linear_bal=0.5309, rbf_cv_bal=0.5403, random_pick=0.5044, oracle=0.5667, null_B=0.5279, null_C=0.3969

## Cells where a rule differs from a baseline (sign-flip two-sided p < 0.05)

| encoder | q | method | baseline | delta | wins/ties/losses | p two-sided | CI95 |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | rule_A | null_C | +0.0330 | 9/0/1 | 0.0078 | [+0.0167, +0.0494] |
| medsiglip-448-v2 | 6 | rule_A | null_C | +0.0718 | 9/0/1 | 0.0039 | [+0.0436, +0.0988] |
| medsiglip-448-v2 | 8 | rule_A | null_C | +0.0898 | 8/0/2 | 0.0078 | [+0.0453, +0.1320] |
| medsiglip-448-v2 | 11 | rule_A | null_C | +0.2165 | 10/0/0 | 0.0020 | [+0.1605, +0.2690] |
| rad-dino | 8 | rule_A | null_C | +0.0838 | 10/0/0 | 0.0020 | [+0.0559, +0.1098] |
| rad-dino | 11 | rule_A | null_C | +0.1990 | 10/0/0 | 0.0020 | [+0.1363, +0.2639] |
| rad-dino | 6 | rule_A | qsvm_bal_beta1 | -0.0184 | 1/1/8 | 0.0391 | [-0.0327, -0.0043] |
| medsiglip-448-v2 | 4 | rule_A | random_pick | +0.0135 | 8/0/2 | 0.0430 | [+0.0024, +0.0259] |
| medsiglip-448-v2 | 8 | rule_A | random_pick | +0.0180 | 7/0/3 | 0.0449 | [+0.0039, +0.0322] |
| medsiglip-448-v2 | 11 | rule_A | random_pick | +0.0497 | 10/0/0 | 0.0020 | [+0.0377, +0.0623] |
| rad-dino | 11 | rule_A | random_pick | +0.0421 | 10/0/0 | 0.0020 | [+0.0338, +0.0512] |
| rad-dino | 6 | rule_B | null_B | +0.0120 | 6/3/1 | 0.0469 | [+0.0038, +0.0206] |
| medsiglip-448-v2 | 6 | rule_B | null_C | +0.0682 | 10/0/0 | 0.0020 | [+0.0415, +0.0956] |
| medsiglip-448-v2 | 8 | rule_B | null_C | +0.0935 | 9/0/1 | 0.0059 | [+0.0479, +0.1353] |
| medsiglip-448-v2 | 11 | rule_B | null_C | +0.2152 | 10/0/0 | 0.0020 | [+0.1595, +0.2682] |
| rad-dino | 6 | rule_B | null_C | +0.0408 | 9/0/1 | 0.0039 | [+0.0196, +0.0630] |
| rad-dino | 8 | rule_B | null_C | +0.0896 | 10/0/0 | 0.0020 | [+0.0620, +0.1148] |
| rad-dino | 11 | rule_B | null_C | +0.1982 | 10/0/0 | 0.0020 | [+0.1345, +0.2636] |
| medsiglip-448-v2 | 8 | rule_B | random_pick | +0.0217 | 9/0/1 | 0.0059 | [+0.0115, +0.0318] |
| medsiglip-448-v2 | 11 | rule_B | random_pick | +0.0485 | 10/0/0 | 0.0020 | [+0.0379, +0.0592] |
| rad-dino | 8 | rule_B | random_pick | +0.0133 | 7/0/3 | 0.0273 | [+0.0048, +0.0225] |
| rad-dino | 11 | rule_B | random_pick | +0.0412 | 10/0/0 | 0.0020 | [+0.0328, +0.0506] |
| medsiglip-448-v2 | 4 | rule_C | null_C | +0.0265 | 8/0/2 | 0.0156 | [+0.0106, +0.0452] |
| medsiglip-448-v2 | 6 | rule_C | null_C | +0.0671 | 9/0/1 | 0.0059 | [+0.0373, +0.0962] |
| medsiglip-448-v2 | 8 | rule_C | null_C | +0.0882 | 9/0/1 | 0.0059 | [+0.0443, +0.1295] |
| medsiglip-448-v2 | 11 | rule_C | null_C | +0.2173 | 10/0/0 | 0.0020 | [+0.1622, +0.2689] |
| rad-dino | 6 | rule_C | null_C | +0.0358 | 8/0/2 | 0.0117 | [+0.0162, +0.0562] |
| rad-dino | 8 | rule_C | null_C | +0.0917 | 10/0/0 | 0.0020 | [+0.0696, +0.1126] |
| rad-dino | 11 | rule_C | null_C | +0.1985 | 10/0/0 | 0.0020 | [+0.1434, +0.2568] |
| medsiglip-448-v2 | 8 | rule_C | random_pick | +0.0164 | 8/0/2 | 0.0137 | [+0.0071, +0.0244] |
| medsiglip-448-v2 | 11 | rule_C | random_pick | +0.0506 | 10/0/0 | 0.0020 | [+0.0405, +0.0601] |
| rad-dino | 8 | rule_C | random_pick | +0.0155 | 8/0/2 | 0.0137 | [+0.0068, +0.0239] |
| rad-dino | 11 | rule_C | random_pick | +0.0415 | 10/0/0 | 0.0020 | [+0.0327, +0.0513] |

Number of (cell, rule, baseline) tests: 180; with p < 0.05 two-sided: 33 (expected by chance at 5 %: 9.0). No multiplicity correction.

## Selected family (share of cells x seeds)

| rule | bsp | hwe | proj | zz | fallback share |
|---|---|---|---|---|---|
| A | 0.94 | 0.00 | 0.01 | 0.04 | 0.00 |
| B | 0.59 | 0.20 | 0.00 | 0.21 | 0.00 |
| C | 0.64 | 0.06 | 0.20 | 0.10 | 0.00 |

## Selected kernel (top 8 per rule)

- rule A: bsp_r1_b0.125 (85), zz_r3_b1 (1), zz_r1_b1 (1), zz_r3_b0.5 (1), proj_r1_b0.125 (1), zz_r3_b0.25 (1)
- rule B: bsp_r1_b0.125 (35), hwe_r2_b0.5 (12), zz_r1_b0.125 (10), bsp_r1_b0.5 (10), bsp_r3_b0.5 (6), zz_r2_b0.125 (6), hwe_r1_b0.125 (5), bsp_r1_b1 (2)
- rule C: bsp_r3_b0.5 (12), bsp_r1_b0.5 (12), proj_r1_b0.125 (10), bsp_r1_b0.125 (10), bsp_r3_b0.25 (9), bsp_r1_b1 (7), bsp_r3_b0.125 (7), zz_r2_b0.125 (7)

## Geometry of the selected kernel (means)

| rule | g(RBF->Q) | s_Q | s_Q/s_RBF | ratio r | eff rank |
|---|---|---|---|---|---|
| A | 2.59 | 2.15 | 0.756 | 0.218 | 3.3 |
| B | 2.15 | 1.86 | 0.606 | 0.418 | 3.2 |
| C | 1.88 | 2.24 | 0.724 | 0.470 | 9.9 |
| oracle | 1.73 | 3.04 | 0.992 | 0.435 | 55.0 |

## Gap closed between random pick and oracle (cell means)

- rule_A: mean over cells 0.355 (random_pick = 0, oracle = 1)
- rule_B: mean over cells 0.400 (random_pick = 0, oracle = 1)
- rule_C: mean over cells 0.402 (random_pick = 0, oracle = 1)
- null_B: mean over cells 0.364 (random_pick = 0, oracle = 1)
- null_C: mean over cells -1.384 (random_pick = 0, oracle = 1)

## Collapse rate (share of runs with no positive prediction or F1 = 0)

- linear_bal: 0.000
- null_B: 0.000
- null_C: 0.069
- oracle: 0.000
- qsvm_bal_beta1: 0.000
- random_pick: 0.013
- rbf_bal: 0.000
- rbf_cv_bal: 0.000
- rule_A: 0.000
- rule_B: 0.000
- rule_C: 0.000
