# 2026-11_method_trained_kernel: summary (Method S1, issue #58)

80 (encoder, q, seed) runs, 8 (encoder, q) cells. Test F1 = minority class (Private), balanced SVC C=1 on raw kernels. "trained" = alignment-trained BSP circuit; "untrained" = paper circuit (beta=1) computed here (max |F1 - step-4 qsvm_bal| over all runs = 0.00e+00); other references from results/2026-11_rerun_v2/all_results.csv (same split and seeds, row keys checked).

## Mean over cells

| classifier | F1 | accuracy | AUC | collapse | train F1 | cells |
|---|---|---|---|---|---|---|
| qsvm_trained | 0.5394 | 0.6534 | 0.7126 | 0.000 | 0.5587 | 8 |
| qsvm_untrained_b1_mine | 0.5362 | 0.6619 | 0.7069 | 0.000 | 0.6096 | 8 |
| qsvm_bal_b0.25 | 0.5354 | 0.6670 | 0.7136 | 0.000 | 0.5522 | 8 |
| svm_linear_bal | 0.5346 | 0.6648 | 0.7132 | 0.000 | 0.5525 | 8 |
| svm_rbf_bal | 0.5377 | 0.6617 | 0.7065 | 0.000 | 0.6101 | 8 |
| svm_rbf_cv | 0.5393 | 0.6635 | 0.7107 | 0.000 | 0.5681 | 8 |

## Mean test F1 per encoder and q (accuracy, AUC in comparison.csv / all_results.csv)

| encoder | q | seeds | qsvm_trained | qsvm_untrained_b1_mine | qsvm_bal_b0.25 | svm_linear_bal | svm_rbf_bal | svm_rbf_cv |
|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 10 | 0.497 | 0.506 | 0.508 | 0.512 | 0.498 | 0.499 |
| medsiglip-v2 | 8 | 10 | 0.532 | 0.523 | 0.523 | 0.526 | 0.527 | 0.530 |
| medsiglip-v2 | 11 | 10 | 0.562 | 0.549 | 0.559 | 0.561 | 0.553 | 0.561 |
| medsiglip-v2 | 16 | 10 | 0.571 | 0.550 | 0.566 | 0.564 | 0.554 | 0.566 |
| rad-dino | 4 | 10 | 0.520 | 0.522 | 0.514 | 0.513 | 0.533 | 0.529 |
| rad-dino | 8 | 10 | 0.538 | 0.539 | 0.529 | 0.525 | 0.535 | 0.530 |
| rad-dino | 11 | 10 | 0.545 | 0.544 | 0.532 | 0.527 | 0.543 | 0.544 |
| rad-dino | 16 | 10 | 0.551 | 0.557 | 0.551 | 0.550 | 0.558 | 0.555 |

## Paired tests (trained minus reference, test F1; exact sign-flip p two-sided; wins/ties/losses over seeds)

| encoder | q | reference | n | dF1 | 95% CI | W/T/L | p | dAUC | dAcc |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_untrained_b1_mine | 10 | -0.009 | [-0.023, +0.006] | 3/0/7 | 0.295 | +0.009 | +0.008 |
| medsiglip-v2 | 4 | qsvm_bal_b0.25 | 10 | -0.010 | [-0.029, +0.009] | 3/0/7 | 0.332 | -0.000 | +0.011 |
| medsiglip-v2 | 4 | svm_linear_bal | 10 | -0.014 | [-0.027, -0.002] | 2/0/8 | 0.070 | +0.002 | +0.016 |
| medsiglip-v2 | 4 | svm_rbf_bal | 10 | -0.001 | [-0.013, +0.013] | 5/0/5 | 0.939 | +0.013 | +0.009 |
| medsiglip-v2 | 4 | svm_rbf_cv | 10 | -0.002 | [-0.015, +0.012] | 5/1/4 | 0.832 | +0.003 | +0.020 |
| medsiglip-v2 | 8 | qsvm_untrained_b1_mine | 10 | +0.009 | [+0.001, +0.019] | 8/0/2 | 0.084 | +0.012 | -0.008 |
| medsiglip-v2 | 8 | qsvm_bal_b0.25 | 10 | +0.008 | [+0.002, +0.015] | 8/0/2 | 0.043 | +0.000 | -0.018 |
| medsiglip-v2 | 8 | svm_linear_bal | 10 | +0.006 | [-0.002, +0.015] | 6/0/4 | 0.266 | +0.001 | -0.013 |
| medsiglip-v2 | 8 | svm_rbf_bal | 10 | +0.004 | [-0.007, +0.014] | 6/0/4 | 0.477 | +0.016 | -0.011 |
| medsiglip-v2 | 8 | svm_rbf_cv | 10 | +0.002 | [-0.011, +0.016] | 5/0/5 | 0.838 | +0.004 | -0.016 |
| medsiglip-v2 | 11 | qsvm_untrained_b1_mine | 10 | +0.013 | [-0.000, +0.025] | 8/0/2 | 0.096 | +0.016 | +0.003 |
| medsiglip-v2 | 11 | qsvm_bal_b0.25 | 10 | +0.003 | [-0.008, +0.013] | 6/0/4 | 0.629 | +0.002 | -0.021 |
| medsiglip-v2 | 11 | svm_linear_bal | 10 | +0.001 | [-0.010, +0.012] | 6/0/4 | 0.777 | +0.001 | -0.021 |
| medsiglip-v2 | 11 | svm_rbf_bal | 10 | +0.009 | [-0.005, +0.025] | 6/0/4 | 0.338 | +0.015 | -0.002 |
| medsiglip-v2 | 11 | svm_rbf_cv | 10 | +0.001 | [-0.006, +0.008] | 3/0/7 | 0.891 | +0.005 | -0.012 |
| medsiglip-v2 | 16 | qsvm_untrained_b1_mine | 10 | +0.021 | [+0.004, +0.039] | 7/0/3 | 0.051 | +0.019 | -0.005 |
| medsiglip-v2 | 16 | qsvm_bal_b0.25 | 10 | +0.004 | [-0.004, +0.011] | 6/0/4 | 0.332 | +0.001 | -0.017 |
| medsiglip-v2 | 16 | svm_linear_bal | 10 | +0.006 | [+0.001, +0.012] | 7/0/3 | 0.045 | -0.000 | -0.015 |
| medsiglip-v2 | 16 | svm_rbf_bal | 10 | +0.016 | [-0.001, +0.030] | 7/0/3 | 0.080 | +0.016 | -0.000 |
| medsiglip-v2 | 16 | svm_rbf_cv | 10 | +0.004 | [-0.005, +0.014] | 7/0/3 | 0.471 | +0.002 | -0.015 |
| rad-dino | 4 | qsvm_untrained_b1_mine | 10 | -0.002 | [-0.014, +0.010] | 5/0/5 | 0.732 | +0.002 | -0.016 |
| rad-dino | 4 | qsvm_bal_b0.25 | 10 | +0.005 | [-0.011, +0.022] | 5/0/5 | 0.566 | -0.002 | -0.016 |
| rad-dino | 4 | svm_linear_bal | 10 | +0.006 | [-0.005, +0.019] | 5/0/5 | 0.348 | -0.002 | -0.014 |
| rad-dino | 4 | svm_rbf_bal | 10 | -0.014 | [-0.022, -0.006] | 1/0/9 | 0.004 | +0.004 | -0.021 |
| rad-dino | 4 | svm_rbf_cv | 10 | -0.010 | [-0.019, -0.003] | 2/0/8 | 0.023 | +0.005 | -0.014 |
| rad-dino | 8 | qsvm_untrained_b1_mine | 10 | -0.001 | [-0.009, +0.008] | 4/0/6 | 0.893 | -0.003 | -0.011 |
| rad-dino | 8 | qsvm_bal_b0.25 | 10 | +0.009 | [-0.003, +0.022] | 7/0/3 | 0.221 | -0.002 | -0.016 |
| rad-dino | 8 | svm_linear_bal | 10 | +0.013 | [+0.002, +0.025] | 7/0/3 | 0.057 | -0.002 | -0.014 |
| rad-dino | 8 | svm_rbf_bal | 10 | +0.003 | [-0.009, +0.016] | 6/0/4 | 0.645 | +0.001 | -0.009 |
| rad-dino | 8 | svm_rbf_cv | 10 | +0.008 | [+0.002, +0.015] | 8/0/2 | 0.035 | +0.001 | -0.008 |
| rad-dino | 11 | qsvm_untrained_b1_mine | 10 | +0.001 | [-0.016, +0.015] | 6/0/4 | 0.922 | -0.004 | -0.010 |
| rad-dino | 11 | qsvm_bal_b0.25 | 10 | +0.013 | [-0.003, +0.029] | 8/0/2 | 0.150 | -0.005 | -0.010 |
| rad-dino | 11 | svm_linear_bal | 10 | +0.018 | [+0.003, +0.037] | 6/0/4 | 0.062 | -0.003 | -0.005 |
| rad-dino | 11 | svm_rbf_bal | 10 | +0.002 | [-0.013, +0.017] | 5/0/5 | 0.781 | -0.007 | -0.011 |
| rad-dino | 11 | svm_rbf_cv | 10 | +0.001 | [-0.009, +0.011] | 5/0/5 | 0.848 | -0.003 | -0.013 |
| rad-dino | 16 | qsvm_untrained_b1_mine | 10 | -0.006 | [-0.024, +0.009] | 6/0/4 | 0.500 | -0.005 | -0.027 |
| rad-dino | 16 | qsvm_bal_b0.25 | 10 | -0.001 | [-0.011, +0.011] | 5/0/5 | 0.906 | -0.002 | -0.021 |
| rad-dino | 16 | svm_linear_bal | 10 | +0.000 | [-0.012, +0.015] | 5/0/5 | 0.947 | -0.001 | -0.024 |
| rad-dino | 16 | svm_rbf_bal | 10 | -0.007 | [-0.028, +0.012] | 3/0/7 | 0.557 | -0.008 | -0.022 |
| rad-dino | 16 | svm_rbf_cv | 10 | -0.004 | [-0.012, +0.005] | 3/0/7 | 0.387 | -0.001 | -0.022 |

## Cells where trained beats / loses to the headline baselines at p < 0.05 (two-sided)

- vs svm_linear_bal: beats in 1/8 cells (medsiglip-v2 q=16 d=+0.006); loses in 0/8; mean delta +0.0047
- vs svm_rbf_cv: beats in 1/8 cells (rad-dino q=8 d=+0.008); loses in 1/8 (rad-dino q=4 d=-0.010); mean delta +0.0000
- vs svm_rbf_bal: beats in 0/8 cells; loses in 1/8 (rad-dino q=4 d=-0.014); mean delta +0.0017
- vs qsvm_untrained_b1_mine: beats in 0/8 cells; loses in 0/8; mean delta +0.0032
- vs qsvm_bal_b0.25: beats in 1/8 cells (medsiglip-v2 q=8 d=+0.008); loses in 0/8; mean delta +0.0039

## Kernel diagnostics before -> after training (mean over seeds)

| encoder | q | g(RBF->Q) | g(lin->Q) | s_Q / s_RBF | effective rank | off-diag mean |
|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 1.36 -> 1.96 | 5.57 -> 7.19 | 0.63 -> 0.45 | 6.6 -> 2.9 | 0.4484 -> 0.7245 |
| medsiglip-v2 | 8 | 1.18 -> 2.26 | 3.69 -> 6.41 | 0.83 -> 0.36 | 27.2 -> 3.0 | 0.2707 -> 0.7424 |
| medsiglip-v2 | 11 | 1.11 -> 2.29 | 2.93 -> 5.85 | 0.97 -> 0.33 | 68.3 -> 3.7 | 0.1912 -> 0.7039 |
| medsiglip-v2 | 16 | 0.98 -> 2.33 | 2.10 -> 5.40 | 1.19 -> 0.30 | 249.6 -> 4.6 | 0.1050 -> 0.6667 |
| rad-dino | 4 | 1.42 -> 1.95 | 4.57 -> 5.35 | 0.70 -> 0.50 | 4.8 -> 2.1 | 0.5660 -> 0.8086 |
| rad-dino | 8 | 1.21 -> 2.09 | 3.05 -> 4.21 | 0.84 -> 0.38 | 16.9 -> 2.5 | 0.3795 -> 0.7790 |
| rad-dino | 11 | 1.16 -> 2.14 | 2.50 -> 3.80 | 0.95 -> 0.33 | 40.4 -> 3.0 | 0.2829 -> 0.7442 |
| rad-dino | 16 | 1.10 -> 2.04 | 1.68 -> 2.55 | 1.17 -> 0.32 | 123.8 -> 3.8 | 0.1823 -> 0.7137 |

## Centred KTA before -> after: train (1,896 rows), validation, test; train F1 of the SVM

| encoder | q | KTA train | KTA val | KTA test | train F1 | mean best step | train s (3 lrs) |
|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | 0.0577 -> 0.0874 | 0.0746 -> 0.1163 | 0.0683 -> 0.0833 | 0.519 -> 0.513 | 133 | 4 |
| medsiglip-v2 | 8 | 0.0619 -> 0.1227 | 0.0798 -> 0.1394 | 0.0761 -> 0.1165 | 0.586 -> 0.555 | 139 | 11 |
| medsiglip-v2 | 11 | 0.0669 -> 0.1531 | 0.0892 -> 0.1745 | 0.0847 -> 0.1474 | 0.650 -> 0.590 | 154 | 57 |
| medsiglip-v2 | 16 | 0.0622 -> 0.1561 | 0.0896 -> 0.1789 | 0.0885 -> 0.1483 | 0.725 -> 0.596 | 137 | 1453 |
| rad-dino | 4 | 0.0585 -> 0.1002 | 0.0635 -> 0.0997 | 0.0653 -> 0.1004 | 0.537 -> 0.535 | 128 | 5 |
| rad-dino | 8 | 0.0515 -> 0.1141 | 0.0619 -> 0.1120 | 0.0629 -> 0.1092 | 0.576 -> 0.550 | 148 | 14 |
| rad-dino | 11 | 0.0490 -> 0.1208 | 0.0628 -> 0.1211 | 0.0625 -> 0.1118 | 0.610 -> 0.560 | 103 | 49 |
| rad-dino | 16 | 0.0468 -> 0.1280 | 0.0648 -> 0.1266 | 0.0652 -> 0.1213 | 0.675 -> 0.570 | 135 | 1309 |

## Learned theta (summary over the seeds of each cell)

| encoder | q | beta_i: mean (sd, range) | mean |phz| | mean |phy| |
|---|---|---|---|---|
| medsiglip-v2 | 4 | 0.662 (sd 0.290, [0.30, 1.05]) | 0.406 | 1.346 |
| medsiglip-v2 | 8 | 0.426 (sd 0.178, [0.09, 0.67]) | 0.219 | 1.408 |
| medsiglip-v2 | 11 | 0.406 (sd 0.180, [0.05, 0.67]) | 0.212 | 1.418 |
| medsiglip-v2 | 16 | 0.306 (sd 0.258, [-0.20, 0.69]) | 0.360 | 1.412 |
| rad-dino | 4 | 0.551 (sd 0.318, [0.10, 0.95]) | 0.542 | 1.094 |
| rad-dino | 8 | 0.394 (sd 0.319, [-0.15, 0.90]) | 0.509 | 1.381 |
| rad-dino | 11 | 0.342 (sd 0.342, [-0.31, 0.91]) | 0.462 | 1.368 |
| rad-dino | 16 | 0.269 (sd 0.333, [-0.32, 0.90]) | 0.476 | 1.305 |

Selected learning rates per cell:
```
lr_selected      0.01  0.03  0.10
model        q                   
medsiglip-v2 4      0     3     7
             8      0     7     3
             11     2     4     4
             16     0     4     6
rad-dino     4      2     2     6
             8      0     4     6
             11     0     2     8
             16     1     2     7
```

## Ablation: layer 2 (trainable Ry/Rz + second CX chain)

| encoder | q | seeds | F1 layer2 | F1 main | KTA val layer2 |
|---|---|---|---|---|---|
| medsiglip-v2 | 8 | 10 | 0.529 | 0.532 | 0.1419 |
| medsiglip-v2 | 11 | 10 | 0.565 | 0.562 | 0.1783 |
| rad-dino | 8 | 10 | 0.532 | 0.538 | 0.1129 |
| rad-dino | 11 | 10 | 0.536 | 0.545 | 0.1213 |

