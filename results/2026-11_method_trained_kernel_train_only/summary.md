# 2026-11_method_trained_kernel: summary (Method S1, issue #58)

80 (encoder, q, seed) runs, 8 (encoder, q) cells. Test F1 = minority class (Private), balanced SVC C=1 on raw kernels. "trained" = alignment-trained BSP circuit; "untrained" = paper circuit (beta=1) computed here (max |F1 - step-4 qsvm_bal| over all runs = 0.00e+00); other references from results/2026-11_rerun_v2/all_results.csv (same split and seeds, row keys checked).

## Mean over cells

| classifier | F1 | accuracy | AUC | collapse | train F1 | cells |
|---|---|---|---|---|---|---|
| qsvm_trained | 0.5393 | 0.6535 | 0.7126 | 0.000 | 0.5587 | 8 |
| qsvm_untrained_b1_mine | 0.5358 | 0.6615 | 0.7068 | 0.000 | 0.6101 | 8 |
| qsvm_bal_b0.25 | 0.5353 | 0.6668 | 0.7136 | 0.000 | 0.5522 | 8 |
| svm_linear_bal | 0.5342 | 0.6644 | 0.7131 | 0.000 | 0.5525 | 8 |
| svm_rbf_bal | 0.5380 | 0.6619 | 0.7064 | 0.000 | 0.6104 | 8 |
| svm_rbf_cv | 0.5396 | 0.6635 | 0.7114 | 0.000 | 0.5699 | 8 |

## Mean test F1 per encoder and q (accuracy, AUC in comparison.csv / all_results.csv)

| encoder | q | seeds | qsvm_trained | qsvm_untrained_b1_mine | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv |
|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 10 | 0.498 | 0.506 | 0.508 | 0.512 | 0.498 | 0.501 |
| medsiglip-v2 | 8 | 10 | 0.532 | 0.522 | 0.522 | 0.526 | 0.527 | 0.530 |
| medsiglip-v2 | 11 | 10 | 0.561 | 0.549 | 0.559 | 0.561 | 0.553 | 0.561 |
| medsiglip-v2 | 16 | 10 | 0.568 | 0.546 | 0.566 | 0.563 | 0.555 | 0.567 |
| rad-dino | 4 | 10 | 0.521 | 0.522 | 0.515 | 0.513 | 0.533 | 0.526 |
| rad-dino | 8 | 10 | 0.538 | 0.539 | 0.529 | 0.524 | 0.536 | 0.531 |
| rad-dino | 11 | 10 | 0.544 | 0.545 | 0.534 | 0.527 | 0.543 | 0.543 |
| rad-dino | 16 | 10 | 0.552 | 0.556 | 0.549 | 0.549 | 0.558 | 0.558 |

## Paired tests (trained minus reference, test F1; exact sign-flip p two-sided; wins/ties/losses over seeds)

| encoder | q | reference | n | dF1 | 95% CI | W/T/L | p | dAUC | dAcc |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_untrained_b1_mine | 10 | -0.008 | [-0.023, +0.007] | 4/0/6 | 0.354 | +0.009 | +0.009 |
| medsiglip-v2 | 4 | qsvm_bal_b0.25 | 10 | -0.009 | [-0.027, +0.010] | 3/0/7 | 0.361 | -0.000 | +0.012 |
| medsiglip-v2 | 4 | svm_linear_bal | 10 | -0.013 | [-0.026, -0.001] | 2/0/8 | 0.078 | +0.001 | +0.016 |
| medsiglip-v2 | 4 | svm_rbf_bal | 10 | +0.001 | [-0.012, +0.014] | 5/0/5 | 0.932 | +0.013 | +0.010 |
| medsiglip-v2 | 4 | svm_rbf_cv | 10 | -0.003 | [-0.015, +0.011] | 4/1/5 | 0.707 | +0.002 | +0.021 |
| medsiglip-v2 | 8 | qsvm_untrained_b1_mine | 10 | +0.009 | [+0.001, +0.019] | 8/0/2 | 0.078 | +0.011 | -0.006 |
| medsiglip-v2 | 8 | qsvm_bal_b0.25 | 10 | +0.009 | [+0.002, +0.017] | 8/0/2 | 0.043 | -0.001 | -0.016 |
| medsiglip-v2 | 8 | svm_linear_bal | 10 | +0.006 | [-0.002, +0.015] | 6/0/4 | 0.283 | -0.000 | -0.012 |
| medsiglip-v2 | 8 | svm_rbf_bal | 10 | +0.004 | [-0.007, +0.014] | 7/0/3 | 0.453 | +0.015 | -0.009 |
| medsiglip-v2 | 8 | svm_rbf_cv | 10 | +0.001 | [-0.012, +0.016] | 4/0/6 | 0.898 | +0.002 | -0.015 |
| medsiglip-v2 | 11 | qsvm_untrained_b1_mine | 10 | +0.013 | [-0.001, +0.025] | 8/0/2 | 0.104 | +0.016 | +0.002 |
| medsiglip-v2 | 11 | qsvm_bal_b0.25 | 10 | +0.003 | [-0.009, +0.014] | 6/0/4 | 0.689 | +0.002 | -0.021 |
| medsiglip-v2 | 11 | svm_linear_bal | 10 | +0.001 | [-0.010, +0.012] | 6/0/4 | 0.842 | +0.001 | -0.021 |
| medsiglip-v2 | 11 | svm_rbf_bal | 10 | +0.008 | [-0.004, +0.024] | 7/0/3 | 0.344 | +0.015 | -0.001 |
| medsiglip-v2 | 11 | svm_rbf_cv | 10 | +0.000 | [-0.007, +0.008] | 5/0/5 | 0.943 | +0.004 | -0.015 |
| medsiglip-v2 | 16 | qsvm_untrained_b1_mine | 10 | +0.022 | [+0.004, +0.040] | 8/0/2 | 0.051 | +0.020 | -0.006 |
| medsiglip-v2 | 16 | qsvm_bal_b0.25 | 10 | +0.002 | [-0.006, +0.010] | 5/0/5 | 0.721 | +0.002 | -0.019 |
| medsiglip-v2 | 16 | svm_linear_bal | 10 | +0.005 | [-0.002, +0.012] | 6/0/4 | 0.266 | +0.001 | -0.017 |
| medsiglip-v2 | 16 | svm_rbf_bal | 10 | +0.013 | [-0.002, +0.026] | 8/0/2 | 0.117 | +0.017 | -0.003 |
| medsiglip-v2 | 16 | svm_rbf_cv | 10 | +0.002 | [-0.009, +0.012] | 5/0/5 | 0.785 | +0.003 | -0.018 |
| rad-dino | 4 | qsvm_untrained_b1_mine | 10 | -0.001 | [-0.012, +0.011] | 4/1/5 | 0.879 | +0.002 | -0.014 |
| rad-dino | 4 | qsvm_bal_b0.25 | 10 | +0.006 | [-0.009, +0.022] | 5/0/5 | 0.496 | -0.002 | -0.015 |
| rad-dino | 4 | svm_linear_bal | 10 | +0.008 | [-0.004, +0.020] | 5/0/5 | 0.254 | -0.002 | -0.012 |
| rad-dino | 4 | svm_rbf_bal | 10 | -0.012 | [-0.019, -0.006] | 1/0/9 | 0.004 | +0.004 | -0.019 |
| rad-dino | 4 | svm_rbf_cv | 10 | -0.005 | [-0.009, -0.001] | 3/0/7 | 0.066 | +0.004 | -0.008 |
| rad-dino | 8 | qsvm_untrained_b1_mine | 10 | -0.001 | [-0.011, +0.008] | 4/0/6 | 0.811 | -0.003 | -0.013 |
| rad-dino | 8 | qsvm_bal_b0.25 | 10 | +0.009 | [-0.004, +0.022] | 7/0/3 | 0.260 | -0.002 | -0.018 |
| rad-dino | 8 | svm_linear_bal | 10 | +0.014 | [+0.003, +0.026] | 7/0/3 | 0.049 | -0.002 | -0.015 |
| rad-dino | 8 | svm_rbf_bal | 10 | +0.001 | [-0.010, +0.013] | 5/0/5 | 0.814 | +0.001 | -0.012 |
| rad-dino | 8 | svm_rbf_cv | 10 | +0.006 | [+0.000, +0.013] | 6/0/4 | 0.113 | +0.002 | -0.010 |
| rad-dino | 11 | qsvm_untrained_b1_mine | 10 | -0.000 | [-0.016, +0.014] | 6/0/4 | 0.979 | -0.005 | -0.010 |
| rad-dino | 11 | qsvm_bal_b0.25 | 10 | +0.010 | [-0.005, +0.023] | 7/0/3 | 0.207 | -0.005 | -0.011 |
| rad-dino | 11 | svm_linear_bal | 10 | +0.017 | [+0.004, +0.032] | 7/0/3 | 0.047 | -0.004 | -0.005 |
| rad-dino | 11 | svm_rbf_bal | 10 | +0.001 | [-0.016, +0.018] | 4/0/6 | 0.928 | -0.007 | -0.012 |
| rad-dino | 11 | svm_rbf_cv | 10 | +0.001 | [-0.009, +0.012] | 4/0/6 | 0.832 | -0.005 | -0.013 |
| rad-dino | 16 | qsvm_untrained_b1_mine | 10 | -0.005 | [-0.023, +0.013] | 6/0/4 | 0.646 | -0.005 | -0.025 |
| rad-dino | 16 | qsvm_bal_b0.25 | 10 | +0.003 | [-0.008, +0.016] | 6/0/4 | 0.660 | -0.002 | -0.018 |
| rad-dino | 16 | svm_linear_bal | 10 | +0.003 | [-0.008, +0.017] | 5/0/5 | 0.719 | -0.001 | -0.021 |
| rad-dino | 16 | svm_rbf_bal | 10 | -0.006 | [-0.028, +0.015] | 3/0/7 | 0.627 | -0.009 | -0.021 |
| rad-dino | 16 | svm_rbf_cv | 10 | -0.006 | [-0.016, +0.006] | 2/0/8 | 0.346 | -0.004 | -0.023 |

## Cells where trained beats / loses to the headline baselines at p < 0.05 (two-sided)

- vs svm_linear_bal: beats in 2/8 cells (rad-dino q=8 d=+0.014, rad-dino q=11 d=+0.017); loses in 0/8; mean delta +0.0051
- vs svm_rbf_cv: beats in 0/8 cells; loses in 0/8; mean delta -0.0003
- vs svm_rbf_bal: beats in 0/8 cells; loses in 1/8 (rad-dino q=4 d=-0.012); mean delta +0.0013
- vs qsvm_untrained_b1_mine: beats in 0/8 cells; loses in 0/8; mean delta +0.0035
- vs qsvm_bal_b0.25: beats in 1/8 cells (medsiglip-v2 q=8 d=+0.009); loses in 0/8; mean delta +0.0040

## Kernel diagnostics before -> after training (mean over seeds)

| encoder | q | g(RBF->Q) | g(lin->Q) | s_Q / s_RBF | effective rank | off-diag mean |
|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 1.36 -> 1.97 | 5.59 -> 7.23 | 0.63 -> 0.45 | 6.7 -> 2.9 | 0.4457 -> 0.7235 |
| medsiglip-v2 | 8 | 1.17 -> 2.25 | 3.71 -> 6.40 | 0.83 -> 0.36 | 27.7 -> 3.2 | 0.2681 -> 0.7274 |
| medsiglip-v2 | 11 | 1.10 -> 2.29 | 2.94 -> 5.87 | 0.97 -> 0.32 | 69.8 -> 3.8 | 0.1886 -> 0.6964 |
| medsiglip-v2 | 16 | 0.97 -> 2.34 | 2.10 -> 5.47 | 1.19 -> 0.30 | 255.7 -> 4.4 | 0.1030 -> 0.6741 |
| rad-dino | 4 | 1.41 -> 1.94 | 4.57 -> 5.33 | 0.70 -> 0.49 | 4.8 -> 2.1 | 0.5639 -> 0.8037 |
| rad-dino | 8 | 1.21 -> 2.08 | 3.05 -> 4.17 | 0.84 -> 0.38 | 17.1 -> 2.5 | 0.3768 -> 0.7815 |
| rad-dino | 11 | 1.16 -> 2.14 | 2.50 -> 3.80 | 0.96 -> 0.33 | 41.0 -> 3.0 | 0.2806 -> 0.7448 |
| rad-dino | 16 | 1.09 -> 2.03 | 1.68 -> 2.55 | 1.18 -> 0.32 | 125.5 -> 3.7 | 0.1806 -> 0.7158 |

## Centred KTA before -> after: train (1,896 rows), validation, test; train F1 of the SVM

| encoder | q | KTA train | KTA val | KTA test | train F1 | mean best step | train s (3 lrs) |
|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 0.0577 -> 0.0873 | 0.0745 -> 0.1163 | 0.0681 -> 0.0833 | 0.519 -> 0.513 | 133 | 7 |
| medsiglip-v2 | 8 | 0.0617 -> 0.1222 | 0.0797 -> 0.1391 | 0.0760 -> 0.1164 | 0.586 -> 0.555 | 120 | 13 |
| medsiglip-v2 | 11 | 0.0668 -> 0.1529 | 0.0892 -> 0.1745 | 0.0846 -> 0.1459 | 0.651 -> 0.590 | 153 | 63 |
| medsiglip-v2 | 16 | 0.0621 -> 0.1564 | 0.0895 -> 0.1789 | 0.0884 -> 0.1486 | 0.726 -> 0.596 | 138 | 1434 |
| rad-dino | 4 | 0.0584 -> 0.0999 | 0.0634 -> 0.0999 | 0.0652 -> 0.1009 | 0.537 -> 0.535 | 114 | 5 |
| rad-dino | 8 | 0.0513 -> 0.1141 | 0.0616 -> 0.1120 | 0.0628 -> 0.1095 | 0.576 -> 0.551 | 147 | 15 |
| rad-dino | 11 | 0.0489 -> 0.1208 | 0.0626 -> 0.1210 | 0.0624 -> 0.1120 | 0.610 -> 0.560 | 103 | 47 |
| rad-dino | 16 | 0.0467 -> 0.1282 | 0.0647 -> 0.1269 | 0.0651 -> 0.1200 | 0.675 -> 0.570 | 127 | 1491 |

## Learned theta (summary over the seeds of each cell)

| encoder | q | beta_i: mean (sd, range) | mean |phz| | mean |phy| |
|---|---|---|---|---|
| medsiglip-v2 | 4 | 0.660 (sd 0.292, [0.30, 1.06]) | 0.404 | 1.345 |
| medsiglip-v2 | 8 | 0.441 (sd 0.187, [0.09, 0.71]) | 0.208 | 1.405 |
| medsiglip-v2 | 11 | 0.412 (sd 0.183, [0.07, 0.69]) | 0.220 | 1.427 |
| medsiglip-v2 | 16 | 0.310 (sd 0.245, [-0.19, 0.68]) | 0.339 | 1.419 |
| rad-dino | 4 | 0.558 (sd 0.324, [0.10, 0.96]) | 0.534 | 1.120 |
| rad-dino | 8 | 0.364 (sd 0.343, [-0.23, 0.90]) | 0.605 | 1.367 |
| rad-dino | 11 | 0.338 (sd 0.343, [-0.31, 0.92]) | 0.434 | 1.373 |
| rad-dino | 16 | 0.256 (sd 0.342, [-0.36, 0.89]) | 0.494 | 1.342 |

Selected learning rates per cell:
```
lr_selected      0.01  0.03  0.10
model        q                   
medsiglip-v2 4      0     3     7
             8      0     7     3
             11     2     3     5
             16     0     5     5
rad-dino     4      1     2     7
             8      0     3     7
             11     0     2     8
             16     0     2     8
```

## Shuffled-label null (training and validation labels permuted; test labels true)

| encoder | q | seeds | F1 trained | F1 untrained | F1 all-positive | AUC trained | AUC untrained | KTA train | KTA val | train F1 | dF1 trained-untrained |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 10 | 0.372 | 0.339 | 0.466 | 0.496 | 0.481 | 0.0011 -> 0.0053 | 0.0127 -> 0.0381 | 0.501 | +0.033 (p 0.133) |
| medsiglip-v2 | 8 | 10 | 0.301 | 0.352 | 0.466 | 0.508 | 0.498 | 0.0022 -> 0.0180 | 0.0187 -> 0.0640 | 0.943 | -0.052 (p 0.027) |
| medsiglip-v2 | 11 | 10 | 0.148 | 0.374 | 0.466 | 0.511 | 0.509 | 0.0029 -> 0.0218 | 0.0250 -> 0.0652 | 0.994 | -0.226 (p 0.002) |
| rad-dino | 4 | 10 | 0.366 | 0.383 | 0.466 | 0.496 | 0.525 | 0.0008 -> 0.0054 | 0.0072 -> 0.0351 | 0.504 | -0.018 (p 0.590) |
| rad-dino | 8 | 10 | 0.280 | 0.373 | 0.466 | 0.495 | 0.502 | 0.0017 -> 0.0188 | 0.0120 -> 0.0638 | 0.950 | -0.093 (p 0.006) |
| rad-dino | 11 | 10 | 0.184 | 0.387 | 0.466 | 0.508 | 0.511 | 0.0025 -> 0.0225 | 0.0164 -> 0.0650 | 0.997 | -0.203 (p 0.002) |

Chance references: AUC 0.5; "F1 all-positive" = 2p/(1+p), the F1 of predicting every row Private.

## Ablation: layer 2 (trainable Ry/Rz + second CX chain)

| encoder | q | seeds | F1 layer2 | F1 main | KTA val layer2 |
|---|---|---|---|---|---|
| medsiglip-v2 | 8 | 10 | 0.530 | 0.532 | 0.1412 |
| medsiglip-v2 | 11 | 10 | 0.566 | 0.561 | 0.1783 |
| rad-dino | 8 | 10 | 0.532 | 0.538 | 0.1124 |
| rad-dino | 11 | 10 | 0.539 | 0.544 | 0.1213 |

