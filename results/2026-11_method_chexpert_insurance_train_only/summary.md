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
| qsvm_unbal | A | 0.529 | 0.549 | 0.579 | 0.576 | 0.558 |
| svm_linear_unbal | A | 0.565 | 0.575 | 0.541 | 0.582 | 0.566 |
| svm_rbf_unbal | A | 0.526 | 0.534 | 0.574 | 0.565 | 0.550 |
| qsvm_bal | B | 0.502 | 0.521 | 0.549 | 0.554 | 0.531 |
| qsvm_bal_b0.25 | B | 0.539 | 0.557 | 0.510 | 0.571 | 0.544 |
| svm_linear_bal | B | 0.546 | 0.546 | 0.521 | 0.561 | 0.544 |
| svm_rbf_bal | B | 0.508 | 0.513 | 0.543 | 0.540 | 0.526 |
| svm_rbf_cv | B | 0.502 | 0.527 | 0.524 | 0.538 | 0.523 |
| logreg_bal | B | 0.552 | 0.549 | 0.521 | 0.570 | 0.548 |

Mean F1 of the other class over all cells: qsvm_unbal 0.496; svm_linear_unbal 0.485; svm_rbf_unbal 0.499; qsvm_bal 0.523; qsvm_bal_b0.25 0.517; svm_linear_bal 0.520; svm_rbf_bal 0.528; svm_rbf_cv 0.369; logreg_bal 0.514

Mean AUC over all cells: qsvm_unbal 0.543; svm_linear_unbal 0.552; svm_rbf_unbal 0.543; qsvm_bal 0.543; qsvm_bal_b0.25 0.552; svm_linear_bal 0.551; svm_rbf_bal 0.545; svm_rbf_cv 0.547; logreg_bal 0.550

Mean recall over all cells: qsvm_unbal 0.588; svm_linear_unbal 0.607; svm_rbf_unbal 0.573; qsvm_bal 0.530; qsvm_bal_b0.25 0.554; svm_linear_bal 0.550; svm_rbf_bal 0.518; svm_rbf_cv 0.624; logreg_bal 0.559

Mean accuracy over all cells: qsvm_unbal 0.533; svm_linear_unbal 0.532; svm_rbf_unbal 0.529; qsvm_bal 0.531; qsvm_bal_b0.25 0.536; svm_linear_bal 0.536; svm_rbf_bal 0.531; svm_rbf_cv 0.519; logreg_bal 0.534

Mean training F1 over all cells: qsvm_unbal 0.727; svm_linear_unbal 0.622; svm_rbf_unbal 0.714; qsvm_bal 0.713; qsvm_bal_b0.25 0.604; svm_linear_bal 0.603; svm_rbf_bal 0.700; svm_rbf_cv 0.633; logreg_bal 0.606

Mean collapse fraction over all cells: qsvm_unbal 0.000; svm_linear_unbal 0.000; svm_rbf_unbal 0.000; qsvm_bal 0.000; qsvm_bal_b0.25 0.000; svm_linear_bal 0.000; svm_rbf_bal 0.000; svm_rbf_cv 0.100; logreg_bal 0.000

### medsiglip: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.549 | 0.577 | 0.542 | 0.517 | 0.540 | 0.566 | 0.532 | 0.522 | 0.555 |
| 8 | 0.529 | 0.567 | 0.520 | 0.513 | 0.536 | 0.544 | 0.492 | 0.499 | 0.559 |
| 11 | 0.519 | 0.559 | 0.523 | 0.495 | 0.540 | 0.538 | 0.497 | 0.488 | 0.552 |
| 16 | 0.519 | 0.557 | 0.520 | 0.484 | 0.541 | 0.536 | 0.510 | 0.497 | 0.542 |

### rad-dino: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.572 | 0.638 | 0.565 | 0.535 | 0.631 | 0.615 | 0.539 | 0.565 | 0.587 |
| 8 | 0.538 | 0.594 | 0.538 | 0.521 | 0.568 | 0.545 | 0.514 | 0.502 | 0.553 |
| 11 | 0.537 | 0.563 | 0.525 | 0.504 | 0.544 | 0.544 | 0.498 | 0.529 | 0.550 |
| 16 | 0.549 | 0.504 | 0.508 | 0.524 | 0.483 | 0.482 | 0.501 | 0.512 | 0.505 |

### xraysiglip: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.604 | 0.565 | 0.608 | 0.568 | 0.549 | 0.549 | 0.571 | 0.529 | 0.530 |
| 8 | 0.577 | 0.527 | 0.571 | 0.541 | 0.496 | 0.511 | 0.537 | 0.529 | 0.515 |
| 11 | 0.573 | 0.549 | 0.573 | 0.549 | 0.491 | 0.512 | 0.532 | 0.529 | 0.524 |
| 16 | 0.561 | 0.525 | 0.546 | 0.538 | 0.504 | 0.514 | 0.533 | 0.509 | 0.516 |

### vit-b32-timm: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | svm_linear_unbal | svm_rbf_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.579 | 0.580 | 0.542 | 0.534 | 0.580 | 0.563 | 0.509 | 0.537 | 0.558 |
| 8 | 0.586 | 0.593 | 0.571 | 0.568 | 0.570 | 0.564 | 0.548 | 0.543 | 0.577 |
| 11 | 0.566 | 0.583 | 0.582 | 0.555 | 0.563 | 0.567 | 0.557 | 0.537 | 0.578 |
| 16 | 0.572 | 0.571 | 0.564 | 0.557 | 0.572 | 0.549 | 0.546 | 0.535 | 0.568 |

## QSVM versus classical, F1, paired over the 10 splits (cell = encoder x q)

| band | QSVM | baseline | cells | QSVM F1 | base F1 | mean delta | cells QSVM ahead | cells equal | cells QSVM behind | ahead at p<0.05 | behind at p<0.05 | split W | T | L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | 16 | 0.558 | 0.566 | -0.0077 | 6 | 0 | 10 | 2 | 3 | 73 | 2 | 85 |
| A | qsvm_unbal | svm_rbf_unbal | 16 | 0.558 | 0.550 | +0.0083 | 10 | 0 | 6 | 2 | 0 | 87 | 13 | 60 |
| B | qsvm_bal | svm_linear_bal | 16 | 0.531 | 0.544 | -0.0123 | 7 | 0 | 9 | 0 | 3 | 63 | 7 | 90 |
| B | qsvm_bal | svm_rbf_bal | 16 | 0.531 | 0.526 | +0.0055 | 10 | 0 | 6 | 1 | 1 | 80 | 14 | 66 |
| B | qsvm_bal | svm_rbf_cv | 16 | 0.531 | 0.523 | +0.0087 | 11 | 0 | 5 | 0 | 0 | 65 | 2 | 93 |
| B | qsvm_bal | logreg_bal | 16 | 0.531 | 0.548 | -0.0166 | 5 | 0 | 11 | 0 | 4 | 71 | 4 | 85 |
| B | qsvm_bal_b0.25 | svm_linear_bal | 16 | 0.544 | 0.544 | +0.0006 | 10 | 0 | 6 | 1 | 0 | 74 | 9 | 77 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | 16 | 0.544 | 0.526 | +0.0184 | 11 | 0 | 5 | 2 | 0 | 87 | 2 | 71 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | 16 | 0.544 | 0.523 | +0.0216 | 12 | 0 | 4 | 0 | 0 | 64 | 5 | 91 |
| B | qsvm_bal_b0.25 | logreg_bal | 16 | 0.544 | 0.548 | -0.0037 | 5 | 0 | 11 | 3 | 2 | 67 | 11 | 82 |

### Pooled over all cells (per-split mean over the cells; cells are strongly dependent, so this p is optimistic)

| band | QSVM | baseline | QSVM F1 | base F1 | delta [95% CI] | W/T/L splits | p two-sided sign-flip |
|---|---|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | 0.558 | 0.566 | -0.0077 [-0.0254, +0.0085] | 5/0/5 | 0.439 |
| A | qsvm_unbal | svm_rbf_unbal | 0.558 | 0.550 | +0.0083 [+0.0016, +0.0140] | 8/0/2 | 0.047 |
| B | qsvm_bal | svm_linear_bal | 0.531 | 0.544 | -0.0123 [-0.0294, +0.0042] | 4/0/6 | 0.203 |
| B | qsvm_bal | svm_rbf_bal | 0.531 | 0.526 | +0.0055 [-0.0021, +0.0131] | 7/0/3 | 0.211 |
| B | qsvm_bal | svm_rbf_cv | 0.531 | 0.523 | +0.0087 [-0.0951, +0.1583] | 4/0/6 | 0.955 |
| B | qsvm_bal | logreg_bal | 0.531 | 0.548 | -0.0166 [-0.0338, +0.0006] | 4/0/6 | 0.105 |
| B | qsvm_bal_b0.25 | svm_linear_bal | 0.544 | 0.544 | +0.0006 [-0.0053, +0.0070] | 4/0/6 | 0.867 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | 0.544 | 0.526 | +0.0184 [+0.0017, +0.0342] | 8/0/2 | 0.072 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | 0.544 | 0.523 | +0.0216 [-0.0831, +0.1738] | 4/0/6 | 0.918 |
| B | qsvm_bal_b0.25 | logreg_bal | 0.544 | 0.548 | -0.0037 [-0.0123, +0.0049] | 4/0/6 | 0.436 |

### Same comparison with AUC (decision_function)

| band | QSVM | baseline | mean delta AUC | cells ahead | cells behind | ahead p<0.05 | behind p<0.05 |
|---|---|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | -0.0093 | 6 | 10 | 1 | 3 |
| A | qsvm_unbal | svm_rbf_unbal | -0.0009 | 6 | 10 | 1 | 1 |
| B | qsvm_bal | svm_linear_bal | -0.0080 | 7 | 9 | 0 | 3 |
| B | qsvm_bal | svm_rbf_bal | -0.0013 | 5 | 11 | 1 | 1 |
| B | qsvm_bal | svm_rbf_cv | -0.0036 | 6 | 10 | 1 | 0 |
| B | qsvm_bal | logreg_bal | -0.0061 | 6 | 10 | 1 | 3 |
| B | qsvm_bal_b0.25 | svm_linear_bal | +0.0008 | 8 | 8 | 0 | 0 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | +0.0075 | 11 | 5 | 2 | 0 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | +0.0052 | 10 | 6 | 0 | 0 |
| B | qsvm_bal_b0.25 | logreg_bal | +0.0027 | 9 | 7 | 3 | 1 |

## Per-cell: qsvm_unbal vs svm_linear_unbal and qsvm_bal vs svm_linear_bal (F1)

| encoder | q | A: Q-lin | A: Q-rbf | B: Qbal-linbal | B: Qbal-rbfcv |
|---|---|---|---|---|---|
| medsiglip | 4 | -0.028 [-0.057,-0.004] 2/0/8 p=0.057 | +0.007 [-0.015,+0.028] 7/0/3 p=0.547 | -0.050 [-0.065,-0.032] 0/1/9 p=0.004 | -0.005 [-0.103,+0.149] 2/0/8 p=0.982 |
| medsiglip | 8 | -0.038 [-0.074,-0.003] 3/0/7 p=0.088 | +0.010 [-0.011,+0.031] 4/1/5 p=0.430 | -0.031 [-0.059,+0.002] 2/0/8 p=0.094 | +0.014 [-0.091,+0.165] 4/0/6 p=0.930 |
| medsiglip | 11 | -0.040 [-0.083,+0.004] 3/0/7 p=0.125 | -0.004 [-0.022,+0.015] 4/1/5 p=0.715 | -0.043 [-0.092,+0.004] 4/0/6 p=0.129 | +0.007 [-0.096,+0.138] 4/0/6 p=0.943 |
| medsiglip | 16 | -0.038 [-0.059,-0.015] 1/1/8 p=0.012 | -0.000 [-0.018,+0.018] 4/0/6 p=0.986 | -0.051 [-0.081,-0.018] 1/1/8 p=0.020 | -0.013 [-0.114,+0.115] 4/0/6 p=0.881 |
| rad-dino | 4 | -0.066 [-0.132,-0.012] 2/0/8 p=0.029 | +0.007 [-0.024,+0.036] 5/2/3 p=0.656 | -0.079 [-0.133,-0.034] 0/0/10 p=0.002 | -0.030 [-0.150,+0.125] 2/0/8 p=0.732 |
| rad-dino | 8 | -0.056 [-0.108,-0.014] 2/0/8 p=0.033 | -0.000 [-0.027,+0.025] 5/2/3 p=0.977 | -0.024 [-0.061,+0.015] 3/0/7 p=0.258 | +0.018 [-0.119,+0.187] 6/0/4 p=0.865 |
| rad-dino | 11 | -0.026 [-0.056,+0.006] 2/0/8 p=0.158 | +0.012 [-0.001,+0.024] 7/0/3 p=0.107 | -0.040 [-0.088,+0.006] 1/0/9 p=0.129 | -0.025 [-0.166,+0.155] 3/0/7 p=0.805 |
| rad-dino | 16 | +0.045 [+0.014,+0.074] 8/0/2 p=0.031 | +0.040 [+0.016,+0.065] 8/0/2 p=0.014 | +0.041 [+0.008,+0.082] 6/2/2 p=0.070 | +0.012 [-0.086,+0.151] 3/0/7 p=0.943 |
| xraysiglip | 4 | +0.040 [+0.005,+0.080] 7/0/3 p=0.082 | -0.004 [-0.016,+0.009] 3/1/6 p=0.574 | +0.019 [-0.018,+0.060] 5/0/5 p=0.400 | +0.039 [-0.081,+0.202] 6/0/4 p=0.754 |
| xraysiglip | 8 | +0.050 [+0.002,+0.092] 7/0/3 p=0.076 | +0.006 [-0.002,+0.015] 5/1/4 p=0.203 | +0.029 [-0.023,+0.077] 6/0/4 p=0.307 | +0.011 [-0.099,+0.174] 4/0/6 p=0.965 |
| xraysiglip | 11 | +0.024 [-0.014,+0.057] 7/0/3 p=0.240 | -0.000 [-0.016,+0.021] 3/1/6 p=0.988 | +0.038 [-0.015,+0.082] 7/1/2 p=0.184 | +0.021 [-0.103,+0.191] 4/0/6 p=0.896 |
| xraysiglip | 16 | +0.036 [+0.008,+0.063] 8/0/2 p=0.043 | +0.015 [+0.003,+0.026] 6/3/1 p=0.031 | +0.024 [-0.002,+0.045] 8/0/2 p=0.104 | +0.029 [-0.078,+0.180] 6/0/4 p=0.871 |
| vit-b32-timm | 4 | -0.002 [-0.035,+0.025] 7/0/3 p=0.930 | +0.036 [-0.003,+0.076] 8/0/2 p=0.121 | -0.029 [-0.063,+0.001] 4/1/5 p=0.145 | -0.003 [-0.101,+0.135] 4/0/6 p=0.973 |
| vit-b32-timm | 8 | -0.007 [-0.053,+0.039] 5/0/5 p=0.775 | +0.015 [+0.001,+0.026] 9/0/1 p=0.057 | +0.003 [-0.043,+0.049] 5/0/5 p=0.879 | +0.024 [-0.091,+0.185] 6/0/4 p=0.891 |
| vit-b32-timm | 11 | -0.017 [-0.043,+0.008] 4/1/5 p=0.266 | -0.016 [-0.041,+0.004] 3/1/6 p=0.223 | -0.012 [-0.049,+0.023] 5/1/4 p=0.562 | +0.018 [-0.089,+0.170] 4/1/5 p=0.926 |
| vit-b32-timm | 16 | +0.002 [-0.038,+0.037] 5/0/5 p=0.934 | +0.008 [-0.027,+0.042] 6/0/4 p=0.652 | +0.008 [-0.024,+0.038] 6/0/4 p=0.641 | +0.022 [-0.072,+0.164] 3/1/6 p=0.949 |

## Power: minimum detectable paired F1 difference

MDE = 3.15 * sd(paired per-split difference) / sqrt(10) (two-sided alpha 0.05, 80% power, t with 9 df), treating the 10 splits as independent: a LOWER bound, the splits share images. Median over all comparison cells 0.055, range 0.015 to 0.271. Test sets: median 63 images, test positives 30 to 38.

| band | QSVM | baseline | median sd of paired diff | MDE (median cell) | MDE (worst cell) |
|---|---|---|---|---|---|
| A | qsvm_unbal | svm_linear_unbal | 0.061 | 0.061 | 0.103 |
| A | qsvm_unbal | svm_rbf_unbal | 0.034 | 0.034 | 0.067 |
| B | qsvm_bal | svm_linear_bal | 0.065 | 0.065 | 0.086 |
| B | qsvm_bal | svm_rbf_bal | 0.035 | 0.035 | 0.059 |
| B | qsvm_bal | svm_rbf_cv | 0.227 | 0.226 | 0.271 |
| B | qsvm_bal | logreg_bal | 0.061 | 0.061 | 0.096 |
| B | qsvm_bal_b0.25 | svm_linear_bal | 0.039 | 0.039 | 0.057 |
| B | qsvm_bal_b0.25 | svm_rbf_bal | 0.075 | 0.074 | 0.095 |
| B | qsvm_bal_b0.25 | svm_rbf_cv | 0.231 | 0.230 | 0.249 |
| B | qsvm_bal_b0.25 | logreg_bal | 0.032 | 0.032 | 0.064 |

## Geometry (train Gram of the beta = 1 BSP kernel, lambda = 0.01 N, mean over the 10 splits)

| encoder | q | g(RBF->Q) | g(Q->RBF) | s_Q | s_RBF | s_Q/s_RBF | eff rank Q | eff rank RBF | eff rank lin | Q offdiag mean | Q offdiag sd | Q frac<0.01 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip | 4 | 1.20 | 1.21 | 1.11 | 1.78 | 0.63 | 7.3 | 13.0 | 3.6 | 0.425 | 0.253 | 0.013 |
| medsiglip | 8 | 1.13 | 1.03 | 3.76 | 4.25 | 0.89 | 26.7 | 30.7 | 6.7 | 0.264 | 0.193 | 0.025 |
| medsiglip | 11 | 1.09 | 1.12 | 5.44 | 5.16 | 1.06 | 48.9 | 40.2 | 8.8 | 0.209 | 0.167 | 0.041 |
| medsiglip | 16 | 1.01 | 1.40 | 8.20 | 6.15 | 1.33 | 116.4 | 53.9 | 12.3 | 0.131 | 0.124 | 0.087 |
| rad-dino | 4 | 1.24 | 1.31 | 1.46 | 1.94 | 0.77 | 4.3 | 7.3 | 2.7 | 0.586 | 0.263 | 0.008 |
| rad-dino | 8 | 1.15 | 1.15 | 3.28 | 3.12 | 1.06 | 14.5 | 11.5 | 4.4 | 0.378 | 0.228 | 0.018 |
| rad-dino | 11 | 1.11 | 1.32 | 5.24 | 4.12 | 1.28 | 36.2 | 19.2 | 6.2 | 0.258 | 0.188 | 0.027 |
| rad-dino | 16 | 1.05 | 1.70 | 8.82 | 5.79 | 1.53 | 114.4 | 32.9 | 9.1 | 0.134 | 0.126 | 0.064 |
| vit-b32-timm | 4 | 1.38 | 1.27 | 1.17 | 2.43 | 0.48 | 7.2 | 18.3 | 3.9 | 0.444 | 0.247 | 0.014 |
| vit-b32-timm | 8 | 1.15 | 1.01 | 4.40 | 5.19 | 0.85 | 31.7 | 43.5 | 7.6 | 0.254 | 0.180 | 0.024 |
| vit-b32-timm | 11 | 1.08 | 1.10 | 6.95 | 6.61 | 1.05 | 73.1 | 62.7 | 10.3 | 0.174 | 0.141 | 0.039 |
| vit-b32-timm | 16 | 0.95 | 1.45 | 10.34 | 7.98 | 1.30 | 190.0 | 87.7 | 14.7 | 0.091 | 0.089 | 0.098 |
| xraysiglip | 4 | 1.24 | 1.21 | 1.18 | 1.82 | 0.65 | 6.9 | 12.9 | 3.6 | 0.446 | 0.263 | 0.017 |
| xraysiglip | 8 | 1.14 | 1.02 | 3.61 | 4.04 | 0.89 | 25.1 | 29.9 | 7.1 | 0.276 | 0.208 | 0.032 |
| xraysiglip | 11 | 1.09 | 1.13 | 5.64 | 5.26 | 1.07 | 50.5 | 39.7 | 9.4 | 0.204 | 0.178 | 0.053 |
| xraysiglip | 16 | 1.03 | 1.36 | 7.99 | 6.38 | 1.25 | 101.9 | 51.7 | 13.1 | 0.141 | 0.143 | 0.109 |

