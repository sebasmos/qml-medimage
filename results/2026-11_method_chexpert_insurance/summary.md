# 2026-11_method_chexpert_insurance: summary

1440 rows, 16 (encoder, q) cells, 10 patient-grouped splits (seeds 0-9). Positive class = Private Insurance. Aggregates only.

## Splits

| seed | n_train | n_test | train_pos | test_pos | test patients |
|---|---|---|---|---|---|
| 0 | 497 | 65 | 256 | 32 | 52 |
| 1 | 485 | 67 | 248 | 38 | 52 |
| 2 | 495 | 63 | 254 | 32 | 52 |
| 3 | 493 | 57 | 251 | 31 | 52 |
| 4 | 484 | 68 | 255 | 30 | 52 |
| 5 | 493 | 63 | 255 | 30 | 52 |
| 6 | 493 | 59 | 250 | 34 | 52 |
| 7 | 497 | 62 | 256 | 31 | 52 |
| 8 | 496 | 65 | 255 | 33 | 52 |
| 9 | 494 | 62 | 259 | 30 | 52 |

Test rows per split: min 57, median 63, max 68; test positives min 30, max 38.

## Embeddings

| encoder | checkpoint | revision | dim | norm mean | norm sd | job |
|---|---|---|---|---|---|---|
| medsiglip | google/medsiglip-448 | 9cea28a1 | 1152 | 6.002 | 0.286 | 27516239 |
| rad-dino | microsoft/rad-dino | 110cbc18 | 768 | 12.766 | 1.260 | 27516239 |
| xraysiglip | StanfordAIMI/XraySigLIP__vit-b-16-siglip-512__webli | e2ad64ee | 768 | 15.170 | 0.615 | 27516239 |
| vit-b32-timm | timm/vit_base_patch32_224.augreg_in21k_ft_in1k | ddee2f84 | 768 | 47.435 | 0.428 | 27516239 |

## Mean test F1 (positive = Private) per classifier, per encoder, averaged over q and the 10 splits

| classifier | band | medsiglip | rad-dino | xraysiglip | vit-b32-timm | ALL |
|---|---|---|---|---|---|---|
| qsvm_unbal | A | 0.528 | 0.550 | 0.580 | 0.577 | 0.559 |
| svm_linear_unbal | A | 0.565 | 0.573 | 0.541 | 0.581 | 0.565 |
| svm_rbf_unbal | A | 0.526 | 0.535 | 0.574 | 0.565 | 0.550 |
| qsvm_bal | B | 0.501 | 0.519 | 0.550 | 0.554 | 0.531 |
| qsvm_bal_b0.25 | B | 0.540 | 0.556 | 0.509 | 0.572 | 0.544 |
| svm_linear_bal | B | 0.546 | 0.547 | 0.522 | 0.561 | 0.544 |
| svm_rbf_bal | B | 0.508 | 0.512 | 0.544 | 0.544 | 0.527 |
| svm_rbf_cv | B | 0.505 | 0.527 | 0.525 | 0.540 | 0.524 |
| logreg_bal | B | 0.551 | 0.549 | 0.521 | 0.571 | 0.548 |

Mean F1 of the other class over all cells: qsvm_unbal 0.495; svm_linear_unbal 0.485; svm_rbf_unbal 0.500; qsvm_bal 0.523; qsvm_bal_b0.25 0.517; svm_linear_bal 0.521; svm_rbf_bal 0.528; svm_rbf_cv 0.371; logreg_bal 0.514

Mean AUC over all cells: qsvm_unbal 0.543; svm_linear_unbal 0.552; svm_rbf_unbal 0.543; qsvm_bal 0.543; qsvm_bal_b0.25 0.552; svm_linear_bal 0.551; svm_rbf_bal 0.545; svm_rbf_cv 0.548; logreg_bal 0.549

Mean recall over all cells: qsvm_unbal 0.589; svm_linear_unbal 0.606; svm_rbf_unbal 0.572; qsvm_bal 0.529; qsvm_bal_b0.25 0.554; svm_linear_bal 0.550; svm_rbf_bal 0.520; svm_rbf_cv 0.625; logreg_bal 0.559

Mean accuracy over all cells: qsvm_unbal 0.533; svm_linear_unbal 0.532; svm_rbf_unbal 0.529; qsvm_bal 0.531; qsvm_bal_b0.25 0.536; svm_linear_bal 0.536; svm_rbf_bal 0.532; svm_rbf_cv 0.521; logreg_bal 0.534

Mean training F1 over all cells: qsvm_unbal 0.726; svm_linear_unbal 0.621; svm_rbf_unbal 0.714; qsvm_bal 0.713; qsvm_bal_b0.25 0.604; svm_linear_bal 0.603; svm_rbf_bal 0.700; svm_rbf_cv 0.631; logreg_bal 0.606

Mean collapse fraction over all cells: qsvm_unbal 0.000; svm_linear_unbal 0.000; svm_rbf_unbal 0.000; qsvm_bal 0.000; qsvm_bal_b0.25 0.000; svm_linear_bal 0.000; svm_rbf_bal 0.000; svm_rbf_cv 0.100; logreg_bal 0.000

### medsiglip: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.549 | 0.578 | 0.542 | 0.517 | 0.543 | 0.566 | 0.535 | 0.523 | 0.555 |
| 8 | 0.528 | 0.567 | 0.520 | 0.509 | 0.537 | 0.544 | 0.493 | 0.495 | 0.557 |
| 11 | 0.518 | 0.559 | 0.517 | 0.496 | 0.539 | 0.538 | 0.497 | 0.492 | 0.552 |
| 16 | 0.515 | 0.557 | 0.524 | 0.480 | 0.542 | 0.536 | 0.506 | 0.510 | 0.542 |

### rad-dino: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.577 | 0.637 | 0.564 | 0.537 | 0.629 | 0.617 | 0.540 | 0.567 | 0.587 |
| 8 | 0.537 | 0.594 | 0.538 | 0.514 | 0.568 | 0.543 | 0.511 | 0.502 | 0.553 |
| 11 | 0.537 | 0.558 | 0.526 | 0.501 | 0.545 | 0.544 | 0.498 | 0.529 | 0.550 |
| 16 | 0.549 | 0.504 | 0.511 | 0.524 | 0.481 | 0.482 | 0.500 | 0.510 | 0.505 |

### xraysiglip: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.606 | 0.563 | 0.607 | 0.569 | 0.548 | 0.549 | 0.573 | 0.527 | 0.530 |
| 8 | 0.578 | 0.527 | 0.573 | 0.545 | 0.497 | 0.511 | 0.540 | 0.528 | 0.514 |
| 11 | 0.575 | 0.548 | 0.572 | 0.549 | 0.489 | 0.510 | 0.533 | 0.527 | 0.524 |
| 16 | 0.561 | 0.527 | 0.544 | 0.536 | 0.502 | 0.515 | 0.530 | 0.518 | 0.516 |

### vit-b32-timm: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.579 | 0.579 | 0.547 | 0.538 | 0.580 | 0.564 | 0.516 | 0.540 | 0.558 |
| 8 | 0.589 | 0.590 | 0.568 | 0.567 | 0.567 | 0.562 | 0.550 | 0.548 | 0.577 |
| 11 | 0.567 | 0.582 | 0.585 | 0.555 | 0.567 | 0.566 | 0.556 | 0.539 | 0.578 |
| 16 | 0.572 | 0.571 | 0.559 | 0.556 | 0.572 | 0.551 | 0.552 | 0.533 | 0.570 |

## QSVM versus classical, F1, paired over the 10 splits (cell = encoder x q)

| band | QSVM | baseline | cells | QSVM F1 | base F1 | mean delta | cells QSVM ahead | cells equal | cells QSVM behind | ahead at p<0.05 | behind at p<0.05 | split W | T | L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | 16 | 0.559 | 0.565 | -0.0065 | 6 | 0 | 10 | 2 | 3 | 76 | 2 | 82 |
| A | qsvm_unbal | svm_rbf_unbal | 16 | 0.559 | 0.550 | +0.0089 | 12 | 0 | 4 | 3 | 0 | 84 | 12 | 64 |
| B | qsvm_bal | svm_linear_bal | 16 | 0.531 | 0.544 | -0.0130 | 7 | 0 | 9 | 0 | 3 | 64 | 5 | 91 |
| B | qsvm_bal | svm_rbf_bal | 16 | 0.531 | 0.527 | +0.0040 | 10 | 0 | 6 | 0 | 0 | 77 | 15 | 68 |
| B | qsvm_bal | svm_rbf_cv | 16 | 0.531 | 0.524 | +0.0066 | 11 | 0 | 5 | 0 | 0 | 65 | 4 | 91 |
| B | qsvm_bal | logreg_bal | 16 | 0.531 | 0.548 | -0.0171 | 5 | 0 | 11 | 0 | 4 | 72 | 2 | 86 |
| B | qsvm_bal_b0.25 | svm_linear_bal | 16 | 0.544 | 0.544 | +0.0003 | 9 | 0 | 7 | 1 | 1 | 74 | 9 | 77 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | 16 | 0.544 | 0.527 | +0.0172 | 11 | 0 | 5 | 2 | 0 | 85 | 2 | 73 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | 16 | 0.544 | 0.524 | +0.0199 | 12 | 0 | 4 | 0 | 0 | 61 | 6 | 93 |
| B | qsvm_bal_b0.25 | logreg_bal | 16 | 0.544 | 0.548 | -0.0038 | 5 | 0 | 11 | 3 | 2 | 71 | 8 | 81 |

### Pooled over all cells (per-split mean over the cells; cells are strongly dependent, so this p is optimistic)

| band | QSVM | baseline | QSVM F1 | base F1 | delta [95% CI] | W/T/L splits | p two-sided sign-flip |
|---|---|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | 0.559 | 0.565 | -0.0065 [-0.0254, +0.0106] | 5/0/5 | 0.525 |
| A | qsvm_unbal | svm_rbf_unbal | 0.559 | 0.550 | +0.0089 [+0.0020, +0.0144] | 9/0/1 | 0.029 |
| B | qsvm_bal | svm_linear_bal | 0.531 | 0.544 | -0.0130 [-0.0308, +0.0040] | 4/0/6 | 0.195 |
| B | qsvm_bal | svm_rbf_bal | 0.531 | 0.527 | +0.0040 [-0.0040, +0.0123] | 7/0/3 | 0.391 |
| B | qsvm_bal | svm_rbf_cv | 0.531 | 0.524 | +0.0066 [-0.0980, +0.1567] | 4/0/6 | 0.963 |
| B | qsvm_bal | logreg_bal | 0.531 | 0.548 | -0.0171 [-0.0352, +0.0008] | 3/0/7 | 0.111 |
| B | qsvm_bal_b0.25 | svm_linear_bal | 0.544 | 0.544 | +0.0003 [-0.0060, +0.0071] | 4/0/6 | 0.936 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | 0.544 | 0.527 | +0.0172 [+0.0002, +0.0335] | 8/0/2 | 0.092 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | 0.544 | 0.524 | +0.0199 [-0.0845, +0.1723] | 4/0/6 | 0.928 |
| B | qsvm_bal_b0.25 | logreg_bal | 0.544 | 0.548 | -0.0038 [-0.0123, +0.0045] | 3/0/7 | 0.428 |

### Same comparison with AUC (decision_function)

| band | QSVM | baseline | mean delta AUC | cells ahead | cells behind | ahead p<0.05 | behind p<0.05 |
|---|---|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | -0.0091 | 6 | 10 | 0 | 3 |
| A | qsvm_unbal | svm_rbf_unbal | -0.0007 | 6 | 10 | 1 | 1 |
| B | qsvm_bal | svm_linear_bal | -0.0081 | 7 | 9 | 0 | 3 |
| B | qsvm_bal | svm_rbf_bal | -0.0013 | 5 | 11 | 1 | 1 |
| B | qsvm_bal | svm_rbf_cv | -0.0042 | 5 | 11 | 1 | 0 |
| B | qsvm_bal | logreg_bal | -0.0061 | 6 | 10 | 1 | 3 |
| B | qsvm_bal_b0.25 | svm_linear_bal | +0.0008 | 8 | 8 | 0 | 0 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | +0.0076 | 11 | 5 | 2 | 0 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | +0.0047 | 10 | 6 | 0 | 0 |
| B | qsvm_bal_b0.25 | logreg_bal | +0.0028 | 9 | 7 | 3 | 1 |

## Per-cell: qsvm_unbal vs svm_linear_unbal and qsvm_bal vs svm_linear_bal (F1)

| encoder | q | A: Q-lin | A: Q-rbf | B: Qbal-linbal | B: Qbal-rbfcv |
|---|---|---|---|---|---|
| medsiglip | 4 | -0.029 [-0.057,-0.006] 2/0/8 p=0.041 | +0.007 [-0.015,+0.028] 7/0/3 p=0.547 | -0.050 [-0.065,-0.032] 0/1/9 p=0.004 | -0.006 [-0.104,+0.148] 2/0/8 p=0.980 |
| medsiglip | 8 | -0.039 [-0.074,-0.005] 3/0/7 p=0.076 | +0.009 [-0.014,+0.031] 4/1/5 p=0.500 | -0.035 [-0.064,-0.001] 2/0/8 p=0.080 | +0.014 [-0.093,+0.166] 5/0/5 p=0.930 |
| medsiglip | 11 | -0.041 [-0.087,+0.004] 3/0/7 p=0.127 | +0.001 [-0.015,+0.018] 4/2/4 p=0.875 | -0.042 [-0.090,+0.006] 4/0/6 p=0.143 | +0.004 [-0.098,+0.139] 4/0/6 p=0.951 |
| medsiglip | 16 | -0.042 [-0.062,-0.021] 1/1/8 p=0.008 | -0.009 [-0.029,+0.010] 3/1/6 p=0.398 | -0.056 [-0.089,-0.020] 2/0/8 p=0.020 | -0.030 [-0.133,+0.102] 3/1/6 p=0.684 |
| rad-dino | 4 | -0.060 [-0.129,-0.005] 2/0/8 p=0.078 | +0.012 [-0.019,+0.041] 5/2/3 p=0.453 | -0.080 [-0.134,-0.036] 0/0/10 p=0.002 | -0.030 [-0.151,+0.125] 2/0/8 p=0.738 |
| rad-dino | 8 | -0.057 [-0.108,-0.015] 2/0/8 p=0.033 | -0.001 [-0.028,+0.023] 5/1/4 p=0.930 | -0.029 [-0.065,+0.010] 2/0/8 p=0.166 | +0.012 [-0.126,+0.182] 5/0/5 p=0.916 |
| rad-dino | 11 | -0.021 [-0.052,+0.010] 2/0/8 p=0.221 | +0.011 [-0.004,+0.026] 6/0/4 p=0.209 | -0.042 [-0.089,+0.003] 1/0/9 p=0.104 | -0.028 [-0.169,+0.154] 3/0/7 p=0.783 |
| rad-dino | 16 | +0.045 [+0.014,+0.074] 8/0/2 p=0.031 | +0.037 [+0.013,+0.062] 7/0/3 p=0.031 | +0.042 [+0.006,+0.085] 6/2/2 p=0.094 | +0.014 [-0.084,+0.153] 4/0/6 p=0.910 |
| xraysiglip | 4 | +0.044 [+0.009,+0.083] 8/0/2 p=0.045 | -0.001 [-0.015,+0.012] 4/0/6 p=0.895 | +0.020 [-0.016,+0.058] 5/0/5 p=0.344 | +0.042 [-0.078,+0.204] 6/0/4 p=0.730 |
| xraysiglip | 8 | +0.051 [+0.003,+0.094] 7/0/3 p=0.072 | +0.005 [-0.004,+0.014] 5/0/5 p=0.303 | +0.033 [-0.017,+0.078] 6/0/4 p=0.223 | +0.017 [-0.097,+0.179] 4/1/5 p=0.941 |
| xraysiglip | 11 | +0.027 [-0.015,+0.063] 7/0/3 p=0.225 | +0.004 [-0.010,+0.019] 5/1/4 p=0.703 | +0.039 [-0.013,+0.082] 7/1/2 p=0.160 | +0.022 [-0.102,+0.192] 4/0/6 p=0.887 |
| xraysiglip | 16 | +0.034 [+0.005,+0.062] 8/0/2 p=0.059 | +0.018 [+0.005,+0.033] 7/2/1 p=0.023 | +0.021 [-0.007,+0.046] 8/0/2 p=0.174 | +0.018 [-0.087,+0.170] 5/0/5 p=0.936 |
| vit-b32-timm | 4 | -0.001 [-0.034,+0.025] 7/0/3 p=0.982 | +0.032 [-0.010,+0.074] 6/1/3 p=0.188 | -0.026 [-0.061,+0.005] 5/0/5 p=0.205 | -0.002 [-0.101,+0.136] 4/0/6 p=0.982 |
| vit-b32-timm | 8 | -0.001 [-0.047,+0.045] 6/0/4 p=0.959 | +0.021 [+0.004,+0.038] 9/0/1 p=0.043 | +0.005 [-0.042,+0.051] 5/0/5 p=0.836 | +0.019 [-0.097,+0.182] 6/0/4 p=0.928 |
| vit-b32-timm | 11 | -0.015 [-0.038,+0.007] 4/1/5 p=0.250 | -0.018 [-0.034,-0.002] 1/1/8 p=0.070 | -0.011 [-0.050,+0.024] 5/1/4 p=0.566 | +0.016 [-0.090,+0.167] 5/0/5 p=0.938 |
| vit-b32-timm | 16 | +0.001 [-0.039,+0.036] 6/0/4 p=0.949 | +0.014 [-0.021,+0.048] 6/0/4 p=0.459 | +0.005 [-0.029,+0.037] 6/0/4 p=0.787 | +0.023 [-0.075,+0.167] 3/2/5 p=0.930 |

## Power: minimum detectable paired F1 difference

MDE = 3.15 * sd(paired per-split difference) / sqrt(10) (two-sided alpha 0.05, 80% power, t with 9 df), treating the 10 splits as independent: a LOWER bound, the splits share images. Median over all comparison cells 0.058, range 0.015 to 0.272. Test sets: median 63 images, test positives 30 to 38.

| band | QSVM | baseline | median sd of paired diff | MDE (median cell) | MDE (worst cell) |
|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | 0.061 | 0.061 | 0.106 |
| A | qsvm_unbal | svm_rbf_unbal | 0.031 | 0.031 | 0.071 |
| B | qsvm_bal | svm_linear_bal | 0.063 | 0.063 | 0.084 |
| B | qsvm_bal | svm_rbf_bal | 0.038 | 0.038 | 0.059 |
| B | qsvm_bal | svm_rbf_cv | 0.228 | 0.227 | 0.272 |
| B | qsvm_bal | logreg_bal | 0.063 | 0.063 | 0.089 |
| B | qsvm_bal_b0.25 | svm_linear_bal | 0.039 | 0.039 | 0.052 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | 0.077 | 0.076 | 0.098 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | 0.232 | 0.231 | 0.250 |
| B | qsvm_bal_b0.25 | logreg_bal | 0.034 | 0.034 | 0.061 |

## Geometry (train Gram of the beta = 1 BSP kernel, lambda = 0.01 N, mean over the 10 splits)

| encoder | q | g(RBF->Q) | g(Q->RBF) | s_Q | s_RBF | s_Q/s_RBF | eff rank Q | eff rank RBF | eff rank lin | Q offdiag mean | Q offdiag sd | Q frac<0.01 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip | 4 | 1.21 | 1.21 | 1.11 | 1.78 | 0.62 | 7.3 | 13.1 | 3.6 | 0.427 | 0.253 | 0.012 |
| medsiglip | 8 | 1.13 | 1.03 | 3.74 | 4.25 | 0.88 | 26.3 | 30.7 | 6.8 | 0.266 | 0.193 | 0.024 |
| medsiglip | 11 | 1.09 | 1.11 | 5.40 | 5.16 | 1.05 | 48.0 | 40.2 | 8.8 | 0.211 | 0.167 | 0.039 |
| medsiglip | 16 | 1.01 | 1.38 | 8.13 | 6.15 | 1.32 | 113.4 | 53.7 | 12.2 | 0.134 | 0.125 | 0.083 |
| rad-dino | 4 | 1.23 | 1.31 | 1.45 | 1.91 | 0.77 | 4.2 | 7.1 | 2.7 | 0.590 | 0.263 | 0.008 |
| rad-dino | 8 | 1.15 | 1.15 | 3.25 | 3.07 | 1.06 | 14.3 | 11.1 | 4.3 | 0.380 | 0.228 | 0.018 |
| rad-dino | 11 | 1.12 | 1.32 | 5.21 | 4.07 | 1.28 | 35.7 | 18.7 | 6.1 | 0.259 | 0.189 | 0.027 |
| rad-dino | 16 | 1.05 | 1.71 | 8.80 | 5.75 | 1.53 | 113.6 | 32.2 | 9.0 | 0.135 | 0.126 | 0.063 |
| vit-b32-timm | 4 | 1.39 | 1.28 | 1.16 | 2.44 | 0.48 | 7.1 | 18.3 | 3.9 | 0.448 | 0.247 | 0.013 |
| vit-b32-timm | 8 | 1.16 | 1.01 | 4.36 | 5.19 | 0.84 | 30.9 | 43.5 | 7.6 | 0.258 | 0.181 | 0.023 |
| vit-b32-timm | 11 | 1.09 | 1.09 | 6.87 | 6.61 | 1.04 | 70.8 | 62.7 | 10.3 | 0.178 | 0.142 | 0.037 |
| vit-b32-timm | 16 | 0.96 | 1.43 | 10.27 | 7.99 | 1.29 | 185.9 | 88.0 | 14.7 | 0.093 | 0.091 | 0.093 |
| xraysiglip | 4 | 1.24 | 1.21 | 1.18 | 1.82 | 0.64 | 6.9 | 12.9 | 3.6 | 0.449 | 0.263 | 0.017 |
| xraysiglip | 8 | 1.14 | 1.02 | 3.58 | 4.04 | 0.89 | 24.7 | 29.8 | 7.0 | 0.279 | 0.208 | 0.031 |
| xraysiglip | 11 | 1.10 | 1.13 | 5.60 | 5.26 | 1.07 | 49.5 | 39.6 | 9.4 | 0.207 | 0.179 | 0.051 |
| xraysiglip | 16 | 1.04 | 1.35 | 7.94 | 6.37 | 1.25 | 100.2 | 51.5 | 13.1 | 0.143 | 0.144 | 0.105 |

