# R6 summary: equivalence of QSVM and classical models (TOST, 90% CI, margins 0.01/0.02/0.03)

Differences are quantum minus classical (metric per set in `equivalence_summary.csv`: minority F1 for step4/R1/R3/R4, balanced accuracy for R2, accuracy for R5). CI = union of seed-cluster and cell-level bootstrap (10,000 each); equivalence bound = max(|lo|,|hi|) of that CI = smallest margin at which the set-level tie holds. Shares are descriptive counts of cells (cells are dependent: shared seeds, images, encoders). Missing per-seed files: none.

## Band B and Band A analog, clean MIMIC (step4), all cells

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| step4 | qsvm_bal vs svm_linear_bal | all | 33 | -0.0035 | [-0.0073, +0.0004] | 0.0073 | 0.03/0.42/0.76 | 0.00/0.06/0.27 | yes |
| step4 | qsvm_bal vs svm_rbf_bal | all | 33 | +0.0007 | [-0.0013, +0.0025] | 0.0025 | 0.30/1.00/1.00 | 0.03/0.24/1.00 | yes |
| step4 | qsvm_bal vs svm_rbf_cv | all | 33 | -0.0056 | [-0.0087, -0.0027] | 0.0087 | 0.06/0.55/0.91 | 0.00/0.00/0.24 | yes |
| step4 | qsvm_bal_b0.25 vs svm_linear_bal | all | 33 | -0.0005 | [-0.0027, +0.0016] | 0.0027 | 0.61/0.97/1.00 | 0.00/0.85/1.00 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_bal | all | 33 | +0.0037 | [+0.0008, +0.0066] | 0.0066 | 0.06/0.39/0.85 | 0.00/0.06/0.21 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_cv | all | 33 | -0.0026 | [-0.0047, -0.0002] | 0.0047 | 0.27/0.85/0.97 | 0.00/0.18/0.82 | yes |
| step4 | qsvm_unbal vs svm_linear_unbal (Band A) | all | 33 | +0.1802 | [+0.1443, +0.2152] | 0.2152 | 0.12/0.15/0.15 | 0.12/0.12/0.15 | no |
| step4 | qsvm_unbal vs svm_rbf_unbal (Band A) | all | 33 | -0.0444 | [-0.0660, -0.0250] | 0.0660 | 0.06/0.27/0.45 | 0.00/0.06/0.18 | no |

## Step4 per encoder

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| step4 | qsvm_bal vs svm_linear_bal | medsiglip-v2 | 11 | -0.0045 | [-0.0092, +0.0011] | 0.0092 | 0.00/0.64/1.00 | 0.00/0.00/0.36 | yes |
| step4 | qsvm_bal vs svm_linear_bal | rad-dino | 11 | +0.0079 | [-0.0005, +0.0163] | 0.0163 | 0.09/0.45/0.73 | 0.00/0.18/0.27 | yes |
| step4 | qsvm_bal vs svm_linear_bal | vit-b32-timm | 11 | -0.0139 | [-0.0219, -0.0063] | 0.0219 | 0.00/0.18/0.55 | 0.00/0.00/0.18 | no |
| step4 | qsvm_bal vs svm_rbf_bal | medsiglip-v2 | 11 | +0.0013 | [-0.0016, +0.0043] | 0.0043 | 0.27/1.00/1.00 | 0.00/0.27/1.00 | yes |
| step4 | qsvm_bal vs svm_rbf_bal | rad-dino | 11 | -0.0001 | [-0.0040, +0.0037] | 0.0040 | 0.36/1.00/1.00 | 0.09/0.18/1.00 | yes |
| step4 | qsvm_bal vs svm_rbf_bal | vit-b32-timm | 11 | +0.0008 | [-0.0037, +0.0055] | 0.0055 | 0.27/1.00/1.00 | 0.00/0.27/1.00 | yes |
| step4 | qsvm_bal vs svm_rbf_cv | medsiglip-v2 | 11 | -0.0049 | [-0.0101, +0.0005] | 0.0101 | 0.00/0.73/1.00 | 0.00/0.00/0.27 | yes |
| step4 | qsvm_bal vs svm_rbf_cv | rad-dino | 11 | +0.0014 | [-0.0041, +0.0075] | 0.0075 | 0.18/0.73/1.00 | 0.00/0.00/0.45 | yes |
| step4 | qsvm_bal vs svm_rbf_cv | vit-b32-timm | 11 | -0.0132 | [-0.0209, -0.0059] | 0.0209 | 0.00/0.18/0.73 | 0.00/0.00/0.00 | no |
| step4 | qsvm_bal_b0.25 vs svm_linear_bal | medsiglip-v2 | 11 | -0.0006 | [-0.0037, +0.0028] | 0.0037 | 0.82/1.00/1.00 | 0.00/1.00/1.00 | yes |
| step4 | qsvm_bal_b0.25 vs svm_linear_bal | rad-dino | 11 | +0.0020 | [-0.0019, +0.0062] | 0.0062 | 0.45/0.91/1.00 | 0.00/0.73/1.00 | yes |
| step4 | qsvm_bal_b0.25 vs svm_linear_bal | vit-b32-timm | 11 | -0.0029 | [-0.0056, -0.0000] | 0.0056 | 0.55/1.00/1.00 | 0.00/0.82/1.00 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_bal | medsiglip-v2 | 11 | +0.0052 | [+0.0001, +0.0099] | 0.0099 | 0.00/0.18/1.00 | 0.00/0.00/0.09 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_bal | rad-dino | 11 | -0.0060 | [-0.0132, +0.0019] | 0.0132 | 0.18/0.55/0.82 | 0.00/0.18/0.45 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_bal | vit-b32-timm | 11 | +0.0118 | [+0.0053, +0.0192] | 0.0192 | 0.00/0.45/0.73 | 0.00/0.00/0.09 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_cv | medsiglip-v2 | 11 | -0.0010 | [-0.0054, +0.0033] | 0.0054 | 0.27/0.73/0.91 | 0.00/0.27/0.73 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_cv | rad-dino | 11 | -0.0046 | [-0.0099, +0.0013] | 0.0099 | 0.09/0.82/1.00 | 0.00/0.00/0.82 | yes |
| step4 | qsvm_bal_b0.25 vs svm_rbf_cv | vit-b32-timm | 11 | -0.0021 | [-0.0045, +0.0002] | 0.0045 | 0.45/1.00/1.00 | 0.00/0.27/0.91 | yes |
| step4 | qsvm_unbal vs svm_linear_unbal (Band A) | medsiglip-v2 | 11 | +0.1409 | [+0.0784, +0.2042] | 0.2042 | 0.09/0.09/0.09 | 0.09/0.09/0.09 | no |
| step4 | qsvm_unbal vs svm_linear_unbal (Band A) | rad-dino | 11 | +0.2289 | [+0.1778, +0.2736] | 0.2736 | 0.00/0.09/0.09 | 0.00/0.00/0.09 | no |
| step4 | qsvm_unbal vs svm_linear_unbal (Band A) | vit-b32-timm | 11 | +0.1706 | [+0.1064, +0.2312] | 0.2312 | 0.27/0.27/0.27 | 0.27/0.27/0.27 | no |
| step4 | qsvm_unbal vs svm_rbf_unbal (Band A) | medsiglip-v2 | 11 | -0.0590 | [-0.1115, -0.0103] | 0.1115 | 0.09/0.27/0.55 | 0.00/0.09/0.18 | no |
| step4 | qsvm_unbal vs svm_rbf_unbal (Band A) | rad-dino | 11 | -0.0408 | [-0.0682, -0.0149] | 0.0682 | 0.00/0.36/0.36 | 0.00/0.00/0.18 | no |
| step4 | qsvm_unbal vs svm_rbf_unbal (Band A) | vit-b32-timm | 11 | -0.0335 | [-0.0528, -0.0165] | 0.0528 | 0.09/0.18/0.45 | 0.00/0.09/0.18 | no |

## R1 best classical, PCA-q features only

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r1 | qsvm_bal vs best_cv | all | 6 | -0.0021 | [-0.0088, +0.0046] | 0.0088 | 0.00/0.83/1.00 | 0.00/0.17/0.83 | yes |
| r1 | qsvm_bal vs best_test | all | 6 | -0.0045 | [-0.0107, +0.0014] | 0.0107 | 0.00/0.67/0.83 | 0.00/0.17/0.83 | yes |
| r1 | qsvm_bal vs hgb | all | 6 | +0.0153 | [+0.0056, +0.0248] | 0.0248 | 0.00/0.17/0.50 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal vs logreg | all | 6 | +0.0020 | [-0.0052, +0.0085] | 0.0085 | 0.00/0.50/0.83 | 0.00/0.17/0.67 | yes |
| r1 | qsvm_bal vs mlp | all | 6 | +0.0002 | [-0.0068, +0.0071] | 0.0071 | 0.00/0.67/0.83 | 0.00/0.00/0.67 | yes |
| r1 | qsvm_bal vs rf | all | 6 | +0.0319 | [+0.0200, +0.0431] | 0.0431 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal vs svm_rbf | all | 6 | -0.0022 | [-0.0088, +0.0044] | 0.0088 | 0.00/0.83/1.00 | 0.00/0.17/0.83 | yes |
| r1 | qsvm_bal_b0.25 vs best_cv | all | 6 | -0.0026 | [-0.0075, +0.0026] | 0.0075 | 0.33/0.67/1.00 | 0.00/0.50/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs best_test | all | 6 | -0.0050 | [-0.0100, +0.0001] | 0.0100 | 0.50/0.83/1.00 | 0.00/0.50/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs hgb | all | 6 | +0.0148 | [+0.0066, +0.0234] | 0.0234 | 0.00/0.33/0.50 | 0.00/0.00/0.33 | no |
| r1 | qsvm_bal_b0.25 vs logreg | all | 6 | +0.0015 | [-0.0026, +0.0057] | 0.0057 | 0.67/1.00/1.00 | 0.00/1.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs mlp | all | 6 | -0.0003 | [-0.0054, +0.0047] | 0.0054 | 0.00/0.83/1.00 | 0.00/0.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs rf | all | 6 | +0.0314 | [+0.0219, +0.0423] | 0.0423 | 0.00/0.00/0.17 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal_b0.25 vs svm_rbf | all | 6 | -0.0027 | [-0.0079, +0.0026] | 0.0079 | 0.33/0.67/1.00 | 0.00/0.50/1.00 | yes |

## R1 per encoder

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r1 | qsvm_bal vs best_cv | medsiglip-448-v2 | 3 | -0.0054 | [-0.0133, +0.0023] | 0.0133 | 0.00/0.67/1.00 | 0.00/0.33/0.67 | yes |
| r1 | qsvm_bal vs best_cv | rad-dino | 3 | +0.0012 | [-0.0073, +0.0102] | 0.0102 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r1 | qsvm_bal vs best_test | medsiglip-448-v2 | 3 | -0.0088 | [-0.0138, -0.0031] | 0.0138 | 0.00/0.33/0.67 | 0.00/0.33/0.67 | yes |
| r1 | qsvm_bal vs best_test | rad-dino | 3 | -0.0001 | [-0.0110, +0.0108] | 0.0110 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r1 | qsvm_bal vs hgb | medsiglip-448-v2 | 3 | +0.0048 | [-0.0064, +0.0165] | 0.0165 | 0.00/0.33/1.00 | 0.00/0.00/0.00 | yes |
| r1 | qsvm_bal vs hgb | rad-dino | 3 | +0.0258 | [+0.0112, +0.0401] | 0.0401 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal vs logreg | medsiglip-448-v2 | 3 | -0.0066 | [-0.0138, +0.0010] | 0.0138 | 0.00/0.67/1.00 | 0.00/0.33/0.67 | yes |
| r1 | qsvm_bal vs logreg | rad-dino | 3 | +0.0107 | [+0.0006, +0.0218] | 0.0218 | 0.00/0.33/0.67 | 0.00/0.00/0.67 | no |
| r1 | qsvm_bal vs mlp | medsiglip-448-v2 | 3 | -0.0053 | [-0.0109, +0.0006] | 0.0109 | 0.00/0.67/1.00 | 0.00/0.00/0.67 | yes |
| r1 | qsvm_bal vs mlp | rad-dino | 3 | +0.0056 | [-0.0071, +0.0195] | 0.0195 | 0.00/0.67/0.67 | 0.00/0.00/0.67 | yes |
| r1 | qsvm_bal vs rf | medsiglip-448-v2 | 3 | +0.0297 | [+0.0136, +0.0468] | 0.0468 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal vs rf | rad-dino | 3 | +0.0340 | [+0.0204, +0.0478] | 0.0478 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal vs svm_rbf | medsiglip-448-v2 | 3 | -0.0056 | [-0.0135, +0.0022] | 0.0135 | 0.00/0.67/1.00 | 0.00/0.33/0.67 | yes |
| r1 | qsvm_bal vs svm_rbf | rad-dino | 3 | +0.0012 | [-0.0073, +0.0102] | 0.0102 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs best_cv | medsiglip-448-v2 | 3 | +0.0011 | [-0.0051, +0.0076] | 0.0076 | 0.33/0.67/1.00 | 0.00/0.33/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs best_cv | rad-dino | 3 | -0.0064 | [-0.0122, +0.0001] | 0.0122 | 0.33/0.67/1.00 | 0.00/0.67/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs best_test | medsiglip-448-v2 | 3 | -0.0023 | [-0.0074, +0.0022] | 0.0074 | 0.67/1.00/1.00 | 0.00/0.67/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs best_test | rad-dino | 3 | -0.0077 | [-0.0152, +0.0007] | 0.0152 | 0.33/0.67/1.00 | 0.00/0.33/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs hgb | medsiglip-448-v2 | 3 | +0.0114 | [+0.0008, +0.0220] | 0.0220 | 0.00/0.33/0.67 | 0.00/0.00/0.33 | no |
| r1 | qsvm_bal_b0.25 vs hgb | rad-dino | 3 | +0.0182 | [+0.0068, +0.0294] | 0.0294 | 0.00/0.33/0.33 | 0.00/0.00/0.33 | no |
| r1 | qsvm_bal_b0.25 vs logreg | medsiglip-448-v2 | 3 | -0.0001 | [-0.0046, +0.0044] | 0.0046 | 1.00/1.00/1.00 | 0.00/1.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs logreg | rad-dino | 3 | +0.0031 | [-0.0030, +0.0101] | 0.0101 | 0.33/1.00/1.00 | 0.00/1.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs mlp | medsiglip-448-v2 | 3 | +0.0013 | [-0.0033, +0.0058] | 0.0058 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs mlp | rad-dino | 3 | -0.0020 | [-0.0117, +0.0079] | 0.0117 | 0.00/0.67/1.00 | 0.00/0.00/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs rf | medsiglip-448-v2 | 3 | +0.0363 | [+0.0212, +0.0524] | 0.0524 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal_b0.25 vs rf | rad-dino | 3 | +0.0265 | [+0.0172, +0.0356] | 0.0356 | 0.00/0.00/0.33 | 0.00/0.00/0.00 | no |
| r1 | qsvm_bal_b0.25 vs svm_rbf | medsiglip-448-v2 | 3 | +0.0009 | [-0.0058, +0.0081] | 0.0081 | 0.33/0.67/1.00 | 0.00/0.33/1.00 | yes |
| r1 | qsvm_bal_b0.25 vs svm_rbf | rad-dino | 3 | -0.0064 | [-0.0121, -0.0001] | 0.0121 | 0.33/0.67/1.00 | 0.00/0.67/1.00 | yes |

## R2 ten UCI sets, all cells

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r2 | qsvm_b0.25 vs linear_bal | all | 16 | -0.0075 | [-0.0161, +0.0010] | 0.0161 | 0.06/0.31/0.50 | 0.00/0.12/0.31 | yes |
| r2 | qsvm_b0.25 vs rbf_bal | all | 16 | -0.0272 | [-0.0429, -0.0125] | 0.0429 | 0.06/0.12/0.50 | 0.00/0.00/0.19 | no |
| r2 | qsvm_b0.25 vs rbf_cv | all | 16 | -0.0274 | [-0.0423, -0.0140] | 0.0423 | 0.06/0.25/0.50 | 0.00/0.06/0.19 | no |
| r2 | qsvm_b1 vs linear_bal | all | 16 | +0.0184 | [+0.0065, +0.0319] | 0.0319 | 0.12/0.56/0.62 | 0.00/0.12/0.44 | no |
| r2 | qsvm_b1 vs rbf_bal | all | 16 | -0.0013 | [-0.0061, +0.0036] | 0.0061 | 0.38/0.75/0.81 | 0.25/0.50/0.81 | yes |
| r2 | qsvm_b1 vs rbf_cv | all | 16 | -0.0015 | [-0.0059, +0.0029] | 0.0059 | 0.12/0.44/0.81 | 0.06/0.12/0.44 | yes |

## R2 per dataset

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r2 | qsvm_b0.25 vs linear_bal | banknote | 1 | -0.0052 | [-0.0097, -0.0019] | 0.0097 | 1.00/1.00/1.00 | 0.00/1.00/1.00 | yes |
| r2 | qsvm_b0.25 vs linear_bal | breast_cancer_wdbc | 2 | -0.0184 | [-0.0255, -0.0112] | 0.0255 | 0.00/0.00/0.50 | 0.00/0.00/0.50 | no |
| r2 | qsvm_b0.25 vs linear_bal | ilpd | 1 | -0.0245 | [-0.0335, -0.0174] | 0.0335 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs linear_bal | ionosphere | 2 | +0.0261 | [+0.0114, +0.0408] | 0.0408 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs linear_bal | pima_diabetes | 1 | +0.0034 | [-0.0138, +0.0217] | 0.0217 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs linear_bal | sonar | 2 | -0.0348 | [-0.0580, -0.0109] | 0.0580 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs linear_bal | spambase | 2 | -0.0255 | [-0.0296, -0.0213] | 0.0296 | 0.00/0.00/0.50 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs linear_bal | statlog_australian | 2 | +0.0056 | [-0.0026, +0.0139] | 0.0139 | 0.00/1.00/1.00 | 0.00/0.00/0.50 | yes |
| r2 | qsvm_b0.25 vs linear_bal | statlog_german | 2 | +0.0057 | [-0.0005, +0.0125] | 0.0125 | 0.00/1.00/1.00 | 0.00/0.50/1.00 | yes |
| r2 | qsvm_b0.25 vs linear_bal | statlog_heart | 1 | -0.0117 | [-0.0350, +0.0000] | 0.0350 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | banknote | 1 | -0.0175 | [-0.0214, -0.0136] | 0.0214 | 0.00/0.00/1.00 | 0.00/0.00/1.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | breast_cancer_wdbc | 2 | -0.0180 | [-0.0299, -0.0065] | 0.0299 | 0.00/0.00/0.50 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | ilpd | 1 | -0.0259 | [-0.0360, -0.0161] | 0.0360 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | ionosphere | 2 | -0.0417 | [-0.0620, -0.0244] | 0.0620 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | pima_diabetes | 1 | +0.0007 | [-0.0215, +0.0224] | 0.0224 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | sonar | 2 | -0.1145 | [-0.1464, -0.0848] | 0.1464 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | spambase | 2 | -0.0350 | [-0.0413, -0.0291] | 0.0413 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | statlog_australian | 2 | +0.0028 | [-0.0030, +0.0097] | 0.0097 | 0.50/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r2 | qsvm_b0.25 vs rbf_bal | statlog_german | 2 | +0.0096 | [-0.0063, +0.0262] | 0.0262 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_bal | statlog_heart | 1 | +0.0008 | [-0.0217, +0.0225] | 0.0225 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | banknote | 1 | -0.0175 | [-0.0214, -0.0136] | 0.0214 | 0.00/0.00/1.00 | 0.00/0.00/1.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | breast_cancer_wdbc | 2 | -0.0188 | [-0.0326, -0.0056] | 0.0326 | 0.00/0.00/0.50 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | ilpd | 1 | -0.0188 | [-0.0368, -0.0028] | 0.0368 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | ionosphere | 2 | -0.0461 | [-0.0656, -0.0302] | 0.0656 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | pima_diabetes | 1 | +0.0046 | [-0.0145, +0.0225] | 0.0225 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | sonar | 2 | -0.0998 | [-0.1266, -0.0702] | 0.1266 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | spambase | 2 | -0.0501 | [-0.0581, -0.0428] | 0.0581 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | statlog_australian | 2 | +0.0039 | [-0.0025, +0.0102] | 0.0102 | 0.50/1.00/1.00 | 0.00/0.50/0.50 | yes |
| r2 | qsvm_b0.25 vs rbf_cv | statlog_german | 2 | +0.0095 | [-0.0010, +0.0210] | 0.0210 | 0.00/0.50/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b0.25 vs rbf_cv | statlog_heart | 1 | -0.0042 | [-0.0150, +0.0067] | 0.0150 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r2 | qsvm_b1 vs linear_bal | banknote | 1 | +0.0123 | [+0.0065, +0.0182] | 0.0182 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r2 | qsvm_b1 vs linear_bal | breast_cancer_wdbc | 2 | -0.0014 | [-0.0073, +0.0049] | 0.0073 | 0.50/1.00/1.00 | 0.00/0.50/1.00 | yes |
| r2 | qsvm_b1 vs linear_bal | ilpd | 1 | +0.0038 | [-0.0064, +0.0150] | 0.0150 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r2 | qsvm_b1 vs linear_bal | ionosphere | 2 | +0.0612 | [+0.0477, +0.0754] | 0.0754 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs linear_bal | pima_diabetes | 1 | +0.0095 | [-0.0164, +0.0369] | 0.0369 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs linear_bal | sonar | 2 | +0.0714 | [+0.0364, +0.1064] | 0.1064 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs linear_bal | spambase | 2 | +0.0077 | [+0.0037, +0.0120] | 0.0120 | 0.50/1.00/1.00 | 0.00/0.50/1.00 | yes |
| r2 | qsvm_b1 vs linear_bal | statlog_australian | 2 | +0.0026 | [-0.0083, +0.0131] | 0.0131 | 0.00/1.00/1.00 | 0.00/0.00/0.50 | yes |
| r2 | qsvm_b1 vs linear_bal | statlog_german | 2 | -0.0068 | [-0.0211, +0.0067] | 0.0211 | 0.00/0.50/0.50 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs linear_bal | statlog_heart | 1 | -0.0008 | [-0.0200, +0.0208] | 0.0208 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs rbf_bal | banknote | 1 | +0.0000 | [+0.0000, +0.0000] | 0.0000 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | breast_cancer_wdbc | 2 | -0.0010 | [-0.0073, +0.0048] | 0.0073 | 0.50/1.00/1.00 | 0.00/1.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | ilpd | 1 | +0.0024 | [-0.0053, +0.0106] | 0.0106 | 0.00/1.00/1.00 | 0.00/1.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | ionosphere | 2 | -0.0066 | [-0.0154, +0.0022] | 0.0154 | 0.50/0.50/0.50 | 0.50/0.50/0.50 | yes |
| r2 | qsvm_b1 vs rbf_bal | pima_diabetes | 1 | +0.0069 | [-0.0056, +0.0200] | 0.0200 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | sonar | 2 | -0.0084 | [-0.0300, +0.0125] | 0.0300 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs rbf_bal | spambase | 2 | -0.0018 | [-0.0046, +0.0010] | 0.0046 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | statlog_australian | 2 | -0.0002 | [-0.0070, +0.0066] | 0.0070 | 0.50/1.00/1.00 | 0.00/0.50/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | statlog_german | 2 | -0.0029 | [-0.0126, +0.0074] | 0.0126 | 0.00/1.00/1.00 | 0.00/0.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_bal | statlog_heart | 1 | +0.0117 | [+0.0033, +0.0208] | 0.0208 | 0.00/0.00/1.00 | 0.00/0.00/1.00 | no |
| r2 | qsvm_b1 vs rbf_cv | banknote | 1 | +0.0000 | [+0.0000, +0.0000] | 0.0000 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r2 | qsvm_b1 vs rbf_cv | breast_cancer_wdbc | 2 | -0.0019 | [-0.0088, +0.0057] | 0.0088 | 0.50/1.00/1.00 | 0.00/0.50/1.00 | yes |
| r2 | qsvm_b1 vs rbf_cv | ilpd | 1 | +0.0095 | [-0.0036, +0.0218] | 0.0218 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs rbf_cv | ionosphere | 2 | -0.0110 | [-0.0191, -0.0024] | 0.0191 | 0.00/0.50/0.50 | 0.00/0.00/0.50 | yes |
| r2 | qsvm_b1 vs rbf_cv | pima_diabetes | 1 | +0.0107 | [-0.0059, +0.0277] | 0.0277 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs rbf_cv | sonar | 2 | +0.0064 | [-0.0200, +0.0359] | 0.0359 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r2 | qsvm_b1 vs rbf_cv | spambase | 2 | -0.0169 | [-0.0200, -0.0137] | 0.0200 | 0.00/0.50/1.00 | 0.00/0.00/1.00 | no |
| r2 | qsvm_b1 vs rbf_cv | statlog_australian | 2 | +0.0009 | [-0.0081, +0.0095] | 0.0095 | 0.00/0.50/1.00 | 0.00/0.00/0.50 | yes |
| r2 | qsvm_b1 vs rbf_cv | statlog_german | 2 | -0.0030 | [-0.0133, +0.0073] | 0.0133 | 0.00/0.50/1.00 | 0.00/0.00/0.00 | yes |
| r2 | qsvm_b1 vs rbf_cv | statlog_heart | 1 | +0.0067 | [-0.0117, +0.0267] | 0.0267 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | no |

## R3 encodings: E0, E0 per dataset, and all variants pooled

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r3 | qsvm vs svm_linear_bal | ALL | 180 | -0.0541 | [-0.0685, -0.0409] | 0.0685 | 0.03/0.19/0.34 | 0.01/0.03/0.20 | no |
| r3 | qsvm vs svm_linear_bal | E0 | 12 | +0.0084 | [+0.0017, +0.0155] | 0.0155 | 0.08/0.50/0.75 | 0.08/0.08/0.50 | yes |
| r3 | qsvm vs svm_linear_bal | E0|breast_cancer | 3 | -0.0006 | [-0.0053, +0.0038] | 0.0053 | 0.33/1.00/1.00 | 0.33/0.33/1.00 | yes |
| r3 | qsvm vs svm_linear_bal | E0|mimic | 6 | +0.0036 | [-0.0036, +0.0110] | 0.0110 | 0.00/0.50/0.83 | 0.00/0.00/0.50 | yes |
| r3 | qsvm vs svm_linear_bal | E0|synthetic_noisy | 3 | +0.0270 | [+0.0168, +0.0370] | 0.0370 | 0.00/0.00/0.33 | 0.00/0.00/0.00 | no |
| r3 | qsvm vs svm_rbf_bal | ALL | 180 | -0.0633 | [-0.0778, -0.0503] | 0.0778 | 0.08/0.33/0.43 | 0.00/0.11/0.32 | no |
| r3 | qsvm vs svm_rbf_bal | E0 | 12 | -0.0013 | [-0.0048, +0.0021] | 0.0048 | 0.25/0.83/1.00 | 0.00/0.42/0.92 | yes |
| r3 | qsvm vs svm_rbf_bal | E0|breast_cancer | 3 | -0.0014 | [-0.0092, +0.0062] | 0.0092 | 0.00/0.33/1.00 | 0.00/0.00/0.67 | yes |
| r3 | qsvm vs svm_rbf_bal | E0|mimic | 6 | -0.0012 | [-0.0055, +0.0031] | 0.0055 | 0.17/1.00/1.00 | 0.00/0.50/1.00 | yes |
| r3 | qsvm vs svm_rbf_bal | E0|synthetic_noisy | 3 | -0.0014 | [-0.0058, +0.0030] | 0.0058 | 0.67/1.00/1.00 | 0.00/0.67/1.00 | yes |

## R4 CheXpert / insurance, all cells

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r4 | qsvm_bal vs svm_linear_bal | all | 16 | -0.0130 | [-0.0281, +0.0020] | 0.0281 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_bal | all | 16 | +0.0040 | [-0.0026, +0.0109] | 0.0109 | 0.06/0.19/0.62 | 0.00/0.06/0.06 | yes |
| r4 | qsvm_bal vs svm_rbf_cv | all | 16 | +0.0066 | [-0.0856, +0.1309] | 0.1309 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_linear_bal | all | 16 | +0.0003 | [-0.0054, +0.0060] | 0.0060 | 0.00/0.19/0.69 | 0.00/0.00/0.00 | yes |
| r4 | qsvm_bal_b0.25 vs svm_rbf_bal | all | 16 | +0.0172 | [+0.0015, +0.0332] | 0.0332 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_cv | all | 16 | +0.0199 | [-0.0728, +0.1469] | 0.1469 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_linear_unbal (Band A) | all | 16 | -0.0065 | [-0.0225, +0.0085] | 0.0225 | 0.00/0.00/0.06 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_rbf_unbal (Band A) | all | 16 | +0.0089 | [+0.0034, +0.0145] | 0.0145 | 0.00/0.25/0.56 | 0.00/0.00/0.12 | yes |

## R4 per encoder

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r4 | qsvm_bal vs svm_linear_bal | medsiglip | 4 | -0.0456 | [-0.0651, -0.0262] | 0.0651 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_linear_bal | rad-dino | 4 | -0.0275 | [-0.0615, +0.0065] | 0.0615 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_linear_bal | vit-b32-timm | 4 | -0.0070 | [-0.0301, +0.0142] | 0.0301 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_linear_bal | xraysiglip | 4 | +0.0281 | [+0.0019, +0.0514] | 0.0514 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_bal | medsiglip | 4 | -0.0071 | [-0.0201, +0.0074] | 0.0201 | 0.25/0.25/0.25 | 0.00/0.25/0.25 | no |
| r4 | qsvm_bal vs svm_rbf_bal | rad-dino | 4 | +0.0070 | [-0.0056, +0.0206] | 0.0206 | 0.00/0.25/0.50 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_bal | vit-b32-timm | 4 | +0.0102 | [-0.0010, +0.0222] | 0.0222 | 0.00/0.25/0.75 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_bal | xraysiglip | 4 | +0.0058 | [-0.0031, +0.0157] | 0.0157 | 0.00/0.00/1.00 | 0.00/0.00/0.00 | yes |
| r4 | qsvm_bal vs svm_rbf_cv | medsiglip | 4 | -0.0044 | [-0.0912, +0.1081] | 0.1081 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_cv | rad-dino | 4 | -0.0079 | [-0.1113, +0.1215] | 0.1215 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_cv | vit-b32-timm | 4 | +0.0141 | [-0.0749, +0.1381] | 0.1381 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal vs svm_rbf_cv | xraysiglip | 4 | +0.0246 | [-0.0756, +0.1591] | 0.1591 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_linear_bal | medsiglip | 4 | -0.0062 | [-0.0183, +0.0064] | 0.0183 | 0.00/0.50/0.75 | 0.00/0.00/0.00 | yes |
| r4 | qsvm_bal_b0.25 vs svm_linear_bal | rad-dino | 4 | +0.0092 | [-0.0018, +0.0196] | 0.0196 | 0.00/0.00/0.75 | 0.00/0.00/0.00 | yes |
| r4 | qsvm_bal_b0.25 vs svm_linear_bal | vit-b32-timm | 4 | +0.0108 | [+0.0018, +0.0190] | 0.0190 | 0.00/0.25/1.00 | 0.00/0.00/0.00 | yes |
| r4 | qsvm_bal_b0.25 vs svm_linear_bal | xraysiglip | 4 | -0.0127 | [-0.0257, -0.0005] | 0.0257 | 0.00/0.00/0.25 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_bal | medsiglip | 4 | +0.0323 | [+0.0075, +0.0569] | 0.0569 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_bal | rad-dino | 4 | +0.0436 | [+0.0083, +0.0733] | 0.0733 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_bal | vit-b32-timm | 4 | +0.0280 | [+0.0046, +0.0513] | 0.0513 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_bal | xraysiglip | 4 | -0.0350 | [-0.0664, -0.0032] | 0.0664 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_cv | medsiglip | 4 | +0.0350 | [-0.0560, +0.1625] | 0.1625 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_cv | rad-dino | 4 | +0.0287 | [-0.0647, +0.1542] | 0.1542 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_cv | vit-b32-timm | 4 | +0.0319 | [-0.0604, +0.1568] | 0.1568 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_bal_b0.25 vs svm_rbf_cv | xraysiglip | 4 | -0.0162 | [-0.1186, +0.1118] | 0.1186 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_linear_unbal (Band A) | medsiglip | 4 | -0.0377 | [-0.0596, -0.0175] | 0.0596 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_linear_unbal (Band A) | rad-dino | 4 | -0.0235 | [-0.0580, +0.0117] | 0.0580 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_linear_unbal (Band A) | vit-b32-timm | 4 | -0.0039 | [-0.0248, +0.0141] | 0.0248 | 0.00/0.00/0.25 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_linear_unbal (Band A) | xraysiglip | 4 | +0.0390 | [+0.0109, +0.0662] | 0.0662 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_rbf_unbal (Band A) | medsiglip | 4 | +0.0019 | [-0.0044, +0.0083] | 0.0083 | 0.00/0.25/1.00 | 0.00/0.00/0.00 | yes |
| r4 | qsvm_unbal vs svm_rbf_unbal (Band A) | rad-dino | 4 | +0.0149 | [+0.0027, +0.0263] | 0.0263 | 0.00/0.00/0.50 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_rbf_unbal (Band A) | vit-b32-timm | 4 | +0.0122 | [-0.0040, +0.0275] | 0.0275 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | no |
| r4 | qsvm_unbal vs svm_rbf_unbal (Band A) | xraysiglip | 4 | +0.0064 | [-0.0003, +0.0132] | 0.0132 | 0.00/0.75/0.75 | 0.00/0.00/0.50 | yes |

## R5 MNIST / Fashion-MNIST, all N pooled per protocol and band

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r5 | qsvm_b1 vs linear | fair|bandA|allN | 48 | +0.0119 | [+0.0088, +0.0150] | 0.0150 | 0.38/0.62/0.83 | 0.15/0.52/0.79 | yes |
| r5 | qsvm_b1 vs linear | fair|bandB|allN | 48 | +0.0118 | [+0.0089, +0.0148] | 0.0148 | 0.42/0.65/0.85 | 0.19/0.60/0.79 | yes |
| r5 | qsvm_b1 vs linear | their|bandA|allN | 48 | +0.0120 | [+0.0081, +0.0158] | 0.0158 | 0.29/0.40/0.62 | 0.15/0.38/0.44 | yes |
| r5 | qsvm_b1 vs linear | their|bandB|allN | 48 | +0.0123 | [+0.0086, +0.0160] | 0.0160 | 0.31/0.46/0.62 | 0.15/0.38/0.46 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandA|allN | 48 | -0.0004 | [-0.0013, +0.0005] | 0.0013 | 0.96/0.98/1.00 | 0.83/0.98/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandB|allN | 48 | -0.0006 | [-0.0013, +0.0001] | 0.0013 | 0.94/1.00/1.00 | 0.90/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandA|allN | 48 | +0.0035 | [+0.0013, +0.0057] | 0.0057 | 0.48/0.73/0.90 | 0.29/0.67/0.69 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandB|allN | 48 | +0.0030 | [+0.0011, +0.0051] | 0.0051 | 0.52/0.77/0.94 | 0.33/0.71/0.77 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandA|allN | 48 | -0.0114 | [-0.0146, -0.0085] | 0.0146 | 0.46/0.60/0.88 | 0.29/0.52/0.73 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandB|allN | 48 | -0.0108 | [-0.0136, -0.0081] | 0.0136 | 0.40/0.67/0.90 | 0.27/0.52/0.75 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandA|allN | 48 | -0.0166 | [-0.0205, -0.0128] | 0.0205 | 0.25/0.38/0.52 | 0.19/0.29/0.35 | no |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandB|allN | 48 | -0.0147 | [-0.0186, -0.0110] | 0.0186 | 0.21/0.40/0.60 | 0.15/0.31/0.35 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandA|allN | 48 | -0.0012 | [-0.0020, -0.0004] | 0.0020 | 0.90/0.98/1.00 | 0.73/0.96/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandB|allN | 48 | -0.0014 | [-0.0021, -0.0006] | 0.0021 | 0.90/0.98/1.00 | 0.69/0.94/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandA|allN | 48 | -0.0039 | [-0.0063, -0.0017] | 0.0063 | 0.62/0.79/0.90 | 0.40/0.73/0.75 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandB|allN | 48 | -0.0028 | [-0.0055, -0.0004] | 0.0055 | 0.58/0.77/0.88 | 0.44/0.73/0.73 | yes |

## R5 per N

| set | comparison | subset | cells | mean diff (Q - C) | 90% CI | equiv. bound | share of cells equiv. at 0.01/0.02/0.03 (CI) | same, Holm-TOST | set-level equiv. at 0.02 |
|---|---|---|---|---|---|---|---|---|---|
| r5 | qsvm_b1 vs linear | fair|bandA|N1000 | 16 | +0.0136 | [+0.0086, +0.0190] | 0.0190 | 0.38/0.62/0.81 | 0.19/0.50/0.75 | yes |
| r5 | qsvm_b1 vs linear | fair|bandA|N200 | 16 | +0.0058 | [+0.0022, +0.0095] | 0.0095 | 0.38/0.69/0.94 | 0.12/0.50/0.88 | yes |
| r5 | qsvm_b1 vs linear | fair|bandA|N2000 | 16 | +0.0161 | [+0.0105, +0.0221] | 0.0221 | 0.38/0.56/0.75 | 0.12/0.56/0.75 | no |
| r5 | qsvm_b1 vs linear | fair|bandB|N1000 | 16 | +0.0134 | [+0.0087, +0.0187] | 0.0187 | 0.44/0.62/0.81 | 0.19/0.62/0.75 | yes |
| r5 | qsvm_b1 vs linear | fair|bandB|N200 | 16 | +0.0058 | [+0.0023, +0.0094] | 0.0094 | 0.44/0.75/1.00 | 0.19/0.62/0.88 | yes |
| r5 | qsvm_b1 vs linear | fair|bandB|N2000 | 16 | +0.0162 | [+0.0106, +0.0222] | 0.0222 | 0.38/0.56/0.75 | 0.19/0.56/0.75 | no |
| r5 | qsvm_b1 vs linear | their|bandA|N1000 | 16 | +0.0124 | [+0.0055, +0.0194] | 0.0194 | 0.44/0.50/0.75 | 0.19/0.50/0.50 | yes |
| r5 | qsvm_b1 vs linear | their|bandA|N200 | 16 | +0.0080 | [+0.0013, +0.0145] | 0.0145 | 0.06/0.12/0.38 | 0.06/0.12/0.12 | yes |
| r5 | qsvm_b1 vs linear | their|bandA|N2000 | 16 | +0.0155 | [+0.0101, +0.0214] | 0.0214 | 0.38/0.56/0.75 | 0.19/0.50/0.69 | no |
| r5 | qsvm_b1 vs linear | their|bandB|N1000 | 16 | +0.0123 | [+0.0054, +0.0198] | 0.0198 | 0.44/0.56/0.75 | 0.12/0.50/0.56 | yes |
| r5 | qsvm_b1 vs linear | their|bandB|N200 | 16 | +0.0086 | [+0.0023, +0.0149] | 0.0149 | 0.12/0.25/0.38 | 0.06/0.12/0.12 | yes |
| r5 | qsvm_b1 vs linear | their|bandB|N2000 | 16 | +0.0158 | [+0.0104, +0.0215] | 0.0215 | 0.38/0.56/0.75 | 0.25/0.50/0.69 | no |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandA|N1000 | 16 | -0.0004 | [-0.0014, +0.0005] | 0.0014 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandA|N200 | 16 | -0.0015 | [-0.0034, +0.0008] | 0.0034 | 0.88/0.94/1.00 | 0.50/0.94/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandA|N2000 | 16 | +0.0007 | [-0.0004, +0.0018] | 0.0018 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandB|N1000 | 16 | -0.0002 | [-0.0012, +0.0008] | 0.0012 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandB|N200 | 16 | -0.0021 | [-0.0034, -0.0008] | 0.0034 | 0.81/1.00/1.00 | 0.69/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandB|N2000 | 16 | +0.0005 | [-0.0006, +0.0016] | 0.0016 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandA|N1000 | 16 | +0.0004 | [-0.0016, +0.0026] | 0.0026 | 0.62/1.00/1.00 | 0.25/0.94/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandA|N200 | 16 | +0.0060 | [+0.0005, +0.0114] | 0.0114 | 0.12/0.25/0.75 | 0.12/0.12/0.12 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandA|N2000 | 16 | +0.0041 | [+0.0017, +0.0067] | 0.0067 | 0.69/0.94/0.94 | 0.50/0.94/0.94 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandB|N1000 | 16 | +0.0006 | [-0.0015, +0.0028] | 0.0028 | 0.62/1.00/1.00 | 0.31/1.00/1.00 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandB|N200 | 16 | +0.0049 | [+0.0000, +0.0097] | 0.0097 | 0.12/0.38/0.81 | 0.12/0.19/0.31 | yes |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandB|N2000 | 16 | +0.0036 | [+0.0011, +0.0063] | 0.0063 | 0.81/0.94/1.00 | 0.56/0.94/1.00 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandA|N1000 | 16 | -0.0127 | [-0.0182, -0.0076] | 0.0182 | 0.38/0.56/0.81 | 0.38/0.50/0.69 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandA|N200 | 16 | -0.0084 | [-0.0145, -0.0034] | 0.0145 | 0.56/0.69/0.94 | 0.12/0.62/0.69 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandA|N2000 | 16 | -0.0133 | [-0.0182, -0.0087] | 0.0182 | 0.44/0.56/0.88 | 0.38/0.44/0.81 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandB|N1000 | 16 | -0.0126 | [-0.0183, -0.0076] | 0.0183 | 0.38/0.62/0.88 | 0.38/0.50/0.69 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandB|N200 | 16 | -0.0061 | [-0.0096, -0.0030] | 0.0096 | 0.38/0.81/0.94 | 0.12/0.62/0.81 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandB|N2000 | 16 | -0.0136 | [-0.0184, -0.0090] | 0.0184 | 0.44/0.56/0.88 | 0.31/0.44/0.75 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandA|N1000 | 16 | -0.0176 | [-0.0235, -0.0119] | 0.0235 | 0.38/0.44/0.50 | 0.19/0.38/0.44 | no |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandA|N200 | 16 | -0.0107 | [-0.0176, -0.0045] | 0.0176 | 0.12/0.19/0.50 | 0.12/0.12/0.12 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandA|N2000 | 16 | -0.0215 | [-0.0290, -0.0143] | 0.0290 | 0.25/0.50/0.56 | 0.25/0.38/0.50 | no |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandB|N1000 | 16 | -0.0170 | [-0.0225, -0.0115] | 0.0225 | 0.25/0.44/0.69 | 0.12/0.44/0.44 | no |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandB|N200 | 16 | -0.0056 | [-0.0109, -0.0005] | 0.0109 | 0.12/0.25/0.62 | 0.12/0.12/0.12 | yes |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandB|N2000 | 16 | -0.0216 | [-0.0283, -0.0149] | 0.0283 | 0.25/0.50/0.50 | 0.19/0.38/0.50 | no |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandA|N1000 | 16 | -0.0002 | [-0.0011, +0.0005] | 0.0011 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandA|N200 | 16 | -0.0025 | [-0.0046, -0.0004] | 0.0046 | 0.69/0.94/1.00 | 0.19/0.88/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandA|N2000 | 16 | -0.0008 | [-0.0016, +0.0001] | 0.0016 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandB|N1000 | 16 | -0.0001 | [-0.0014, +0.0011] | 0.0014 | 0.94/1.00/1.00 | 0.94/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandB|N200 | 16 | -0.0030 | [-0.0045, -0.0015] | 0.0045 | 0.75/0.94/1.00 | 0.12/0.81/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandB|N2000 | 16 | -0.0011 | [-0.0018, -0.0005] | 0.0018 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandA|N1000 | 16 | -0.0008 | [-0.0021, +0.0005] | 0.0021 | 0.69/1.00/1.00 | 0.38/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandA|N200 | 16 | -0.0090 | [-0.0158, -0.0030] | 0.0158 | 0.19/0.38/0.69 | 0.12/0.19/0.25 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandA|N2000 | 16 | -0.0018 | [-0.0028, -0.0007] | 0.0028 | 1.00/1.00/1.00 | 0.69/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandB|N1000 | 16 | -0.0005 | [-0.0022, +0.0013] | 0.0022 | 0.62/1.00/1.00 | 0.31/1.00/1.00 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandB|N200 | 16 | -0.0060 | [-0.0137, +0.0010] | 0.0137 | 0.19/0.31/0.62 | 0.12/0.19/0.19 | yes |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandB|N2000 | 16 | -0.0020 | [-0.0029, -0.0010] | 0.0029 | 0.94/1.00/1.00 | 0.88/1.00/1.00 | yes |

## Robustness: share of cells equivalent after Nadeau-Bengio variance correction (all subsets 'all'/'allN'/'ALL')

| set | comparison | subset | cells | nb 0.01/0.02/0.03 | median per-cell bound (bootstrap) | max per-cell bound |
|---|---|---|---|---|---|---|
| r1 | qsvm_bal vs best_cv | all | 6 | 0.00/0.17/0.83 | 0.0167 | 0.0298 |
| r1 | qsvm_bal vs best_test | all | 6 | 0.00/0.17/0.83 | 0.0183 | 0.0303 |
| r1 | qsvm_bal vs hgb | all | 6 | 0.00/0.00/0.17 | 0.0299 | 0.0504 |
| r1 | qsvm_bal vs logreg | all | 6 | 0.00/0.17/0.67 | 0.0189 | 0.0384 |
| r1 | qsvm_bal vs mlp | all | 6 | 0.00/0.00/0.67 | 0.0191 | 0.0385 |
| r1 | qsvm_bal vs rf | all | 6 | 0.00/0.00/0.00 | 0.0509 | 0.0749 |
| r1 | qsvm_bal vs svm_rbf | all | 6 | 0.00/0.17/0.83 | 0.0166 | 0.0300 |
| r1 | qsvm_bal_b0.25 vs best_cv | all | 6 | 0.00/0.50/0.67 | 0.0131 | 0.0271 |
| r1 | qsvm_bal_b0.25 vs best_test | all | 6 | 0.00/0.50/0.67 | 0.0124 | 0.0272 |
| r1 | qsvm_bal_b0.25 vs hgb | all | 6 | 0.00/0.00/0.33 | 0.0305 | 0.0434 |
| r1 | qsvm_bal_b0.25 vs logreg | all | 6 | 0.17/0.67/1.00 | 0.0079 | 0.0182 |
| r1 | qsvm_bal_b0.25 vs mlp | all | 6 | 0.00/0.17/0.67 | 0.0169 | 0.0215 |
| r1 | qsvm_bal_b0.25 vs rf | all | 6 | 0.00/0.00/0.00 | 0.0463 | 0.0882 |
| r1 | qsvm_bal_b0.25 vs svm_rbf | all | 6 | 0.00/0.50/0.67 | 0.0132 | 0.0270 |
| r2 | qsvm_b0.25 vs linear_bal | all | 16 | 0.00/0.12/0.38 | 0.0291 | 0.0750 |
| r2 | qsvm_b0.25 vs rbf_bal | all | 16 | 0.00/0.06/0.25 | 0.0322 | 0.1482 |
| r2 | qsvm_b0.25 vs rbf_cv | all | 16 | 0.00/0.06/0.31 | 0.0328 | 0.1391 |
| r2 | qsvm_b1 vs linear_bal | all | 16 | 0.06/0.25/0.56 | 0.0181 | 0.1573 |
| r2 | qsvm_b1 vs rbf_bal | all | 16 | 0.25/0.50/0.81 | 0.0121 | 0.0450 |
| r2 | qsvm_b1 vs rbf_cv | all | 16 | 0.06/0.12/0.50 | 0.0211 | 0.0645 |
| r3 | qsvm vs svm_linear_bal | ALL | 180 | 0.02/0.04/0.24 | 0.0427 | 0.9163 |
| r3 | qsvm vs svm_rbf_bal | ALL | 180 | 0.01/0.14/0.33 | 0.0384 | 0.9028 |
| r4 | qsvm_bal vs svm_linear_bal | all | 16 | 0.00/0.00/0.00 | 0.0616 | 0.1231 |
| r4 | qsvm_bal vs svm_rbf_bal | all | 16 | 0.00/0.06/0.12 | 0.0274 | 0.0489 |
| r4 | qsvm_bal vs svm_rbf_cv | all | 16 | 0.00/0.00/0.00 | 0.1408 | 0.1734 |
| r4 | qsvm_bal_b0.25 vs svm_linear_bal | all | 16 | 0.00/0.00/0.06 | 0.0280 | 0.0490 |
| r4 | qsvm_bal_b0.25 vs svm_rbf_bal | all | 16 | 0.00/0.00/0.00 | 0.0753 | 0.1416 |
| r4 | qsvm_bal_b0.25 vs svm_rbf_cv | all | 16 | 0.00/0.00/0.00 | 0.1558 | 0.1972 |
| r4 | qsvm_unbal vs svm_linear_unbal (Band A) | all | 16 | 0.00/0.00/0.00 | 0.0586 | 0.1167 |
| r4 | qsvm_unbal vs svm_rbf_unbal (Band A) | all | 16 | 0.00/0.06/0.25 | 0.0262 | 0.0674 |
| r5 | qsvm_b1 vs linear | fair|bandA|allN | 48 | 0.10/0.33/0.50 | 0.0130 | 0.0532 |
| r5 | qsvm_b1 vs linear | fair|bandB|allN | 48 | 0.08/0.33/0.48 | 0.0136 | 0.0522 |
| r5 | qsvm_b1 vs linear | their|bandA|allN | 48 | 0.15/0.38/0.44 | 0.0240 | 0.0580 |
| r5 | qsvm_b1 vs linear | their|bandB|allN | 48 | 0.15/0.38/0.44 | 0.0234 | 0.0540 |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandA|allN | 48 | 0.44/0.75/0.83 | 0.0048 | 0.0220 |
| r5 | qsvm_b1 vs rbf (untuned) | fair|bandB|allN | 48 | 0.44/0.75/0.88 | 0.0043 | 0.0115 |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandA|allN | 48 | 0.27/0.60/0.69 | 0.0105 | 0.0600 |
| r5 | qsvm_b1 vs rbf (untuned) | their|bandB|allN | 48 | 0.33/0.67/0.75 | 0.0090 | 0.0520 |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandA|allN | 48 | 0.19/0.33/0.42 | 0.0143 | 0.0643 |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | fair|bandB|allN | 48 | 0.19/0.31/0.42 | 0.0145 | 0.0599 |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandA|allN | 48 | 0.19/0.29/0.35 | 0.0278 | 0.0678 |
| r5 | qsvm_b1 vs rbf_cv (untuned Q vs tuned RBF) | their|bandB|allN | 48 | 0.15/0.27/0.35 | 0.0260 | 0.0618 |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandA|allN | 48 | 0.42/0.67/0.71 | 0.0051 | 0.0200 |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | fair|bandB|allN | 48 | 0.40/0.69/0.71 | 0.0048 | 0.0201 |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandA|allN | 48 | 0.38/0.69/0.75 | 0.0079 | 0.0660 |
| r5 | qsvm_b1_cvC vs rbf_cv (tuned) | their|bandB|allN | 48 | 0.33/0.65/0.73 | 0.0077 | 0.0680 |
| step4 | qsvm_bal vs svm_linear_bal | all | 33 | 0.03/0.18/0.48 | 0.0224 | 0.0406 |
| step4 | qsvm_bal vs svm_rbf_bal | all | 33 | 0.09/0.55/1.00 | 0.0119 | 0.0195 |
| step4 | qsvm_bal vs svm_rbf_cv | all | 33 | 0.00/0.18/0.67 | 0.0188 | 0.0353 |
| step4 | qsvm_bal_b0.25 vs svm_linear_bal | all | 33 | 0.09/0.85/1.00 | 0.0087 | 0.0207 |
| step4 | qsvm_bal_b0.25 vs svm_rbf_bal | all | 33 | 0.00/0.12/0.48 | 0.0204 | 0.0349 |
| step4 | qsvm_bal_b0.25 vs svm_rbf_cv | all | 33 | 0.00/0.52/0.85 | 0.0116 | 0.0320 |
| step4 | qsvm_unbal vs svm_linear_unbal (Band A) | all | 33 | 0.12/0.15/0.15 | 0.2779 | 0.3761 |
| step4 | qsvm_unbal vs svm_rbf_unbal (Band A) | all | 33 | 0.06/0.18/0.33 | 0.0362 | 0.3448 |

## R1 classical picked as 'best' per cell

| encoder | q | best by CV F1 | best by test F1 |
|---|---|---|---|
| medsiglip-448-v2 | 16 | logreg | svm_rbf |
| medsiglip-448-v2 | 4 | svm_rbf | logreg |
| medsiglip-448-v2 | 8 | svm_rbf | mlp |
| rad-dino | 16 | svm_rbf | svm_rbf |
| rad-dino | 4 | svm_rbf | svm_rbf |
| rad-dino | 8 | svm_rbf | mlp |
