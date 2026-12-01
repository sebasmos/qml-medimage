# 2026-11_method_best_classical: summary (aggregates only)

400 classical rows, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Test F1 of class 1 (Private). Classical models tuned by 5-fold CV F1 on the train split; QSVM untuned (C = 1), from rerun_v2. Best classical chosen by CV F1 (never by test); `oracle` = best by test, optimistic.

## Mean test F1 (sd) per classifier and feature set; AUC in the second table

| encoder | features | logreg | svm_rbf | rf | hgb | mlp |
|---|---|---|---|---|---|---|
| medsiglip-448-v2 | pca q=4 | 0.508 (0.042) | 0.499 (0.046) | 0.483 (0.063) | 0.499 (0.042) | 0.501 (0.045) |
| medsiglip-448-v2 | pca q=8 | 0.525 (0.048) | 0.530 (0.053) | 0.501 (0.048) | 0.519 (0.038) | 0.531 (0.044) |
| medsiglip-448-v2 | pca q=16 | 0.566 (0.026) | 0.566 (0.018) | 0.505 (0.059) | 0.546 (0.043) | 0.562 (0.035) |
| medsiglip-448-v2 | full embedding | 0.584 (0.037) | 0.559 (0.027) | 0.495 (0.053) | 0.547 (0.036) | 0.503 (0.044) |
| rad-dino | pca q=4 | 0.517 (0.021) | 0.529 (0.022) | 0.500 (0.028) | 0.512 (0.030) | 0.526 (0.023) |
| rad-dino | pca q=8 | 0.525 (0.021) | 0.530 (0.018) | 0.505 (0.022) | 0.511 (0.029) | 0.536 (0.028) |
| rad-dino | pca q=16 | 0.544 (0.030) | 0.555 (0.021) | 0.508 (0.023) | 0.520 (0.030) | 0.544 (0.029) |
| rad-dino | full embedding | 0.565 (0.031) | 0.535 (0.027) | 0.417 (0.042) | 0.549 (0.021) | 0.496 (0.047) |

(cN = N collapsed seeds of 10.)

| encoder | features (AUC) | logreg | svm_rbf | rf | hgb | mlp |
|---|---|---|---|---|---|---|
| medsiglip-448-v2 | pca q=4 | 0.670 | 0.670 | 0.660 | 0.665 | 0.666 |
| medsiglip-448-v2 | pca q=8 | 0.709 | 0.704 | 0.701 | 0.695 | 0.703 |
| medsiglip-448-v2 | pca q=16 | 0.749 | 0.746 | 0.729 | 0.723 | 0.740 |
| medsiglip-448-v2 | full embedding | 0.756 | 0.748 | 0.745 | 0.738 | 0.705 |
| rad-dino | pca q=4 | 0.695 | 0.688 | 0.677 | 0.681 | 0.697 |
| rad-dino | pca q=8 | 0.707 | 0.704 | 0.692 | 0.687 | 0.709 |
| rad-dino | pca q=16 | 0.719 | 0.721 | 0.712 | 0.697 | 0.717 |
| rad-dino | full embedding | 0.749 | 0.752 | 0.745 | 0.726 | 0.713 |

## QSVM reference (rerun_v2, mean test F1, sd)

| encoder | q | qsvm_bal | qsvm_bal_b0.25 |
|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.506 (0.044) | 0.508 (0.052) |
| medsiglip-448-v2 | 8 | 0.523 (0.042) | 0.523 (0.049) |
| medsiglip-448-v2 | 16 | 0.550 (0.035) | 0.566 (0.026) |
| rad-dino | 4 | 0.522 (0.022) | 0.515 (0.019) |
| rad-dino | 8 | 0.539 (0.024) | 0.529 (0.020) |
| rad-dino | 16 | 0.557 (0.025) | 0.551 (0.023) |

## QSVM vs best classical, candset=pooled, selection=cv

delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.

| encoder | q | qsvm | QSVM F1 | best classical F1 | delta | W/T/L | p1 | p2 | picks |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | qsvm_bal | 0.506 | 0.584 | -0.078 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 4 | qsvm_bal_b0.25 | 0.508 | 0.584 | -0.076 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 8 | qsvm_bal | 0.523 | 0.584 | -0.061 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 8 | qsvm_bal_b0.25 | 0.523 | 0.584 | -0.060 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 16 | qsvm_bal | 0.550 | 0.572 | -0.023 | 3/0/7 | 0.950 | 0.102 | full:logreg=6 pca:logreg=2 pca:svm_rbf=1 pca:mlp=1 |
| medsiglip-448-v2 | 16 | qsvm_bal_b0.25 | 0.566 | 0.572 | -0.006 | 6/0/4 | 0.775 | 0.451 | full:logreg=6 pca:logreg=2 pca:svm_rbf=1 pca:mlp=1 |
| rad-dino | 4 | qsvm_bal | 0.522 | 0.565 | -0.043 | 1/0/9 | 0.999 | 0.004 | full:logreg=10 |
| rad-dino | 4 | qsvm_bal_b0.25 | 0.515 | 0.565 | -0.050 | 1/0/9 | 0.998 | 0.006 | full:logreg=10 |
| rad-dino | 8 | qsvm_bal | 0.539 | 0.565 | -0.026 | 2/0/8 | 0.986 | 0.029 | full:logreg=10 |
| rad-dino | 8 | qsvm_bal_b0.25 | 0.529 | 0.565 | -0.036 | 2/0/8 | 0.989 | 0.023 | full:logreg=10 |
| rad-dino | 16 | qsvm_bal | 0.557 | 0.565 | -0.008 | 4/1/5 | 0.736 | 0.531 | full:logreg=10 |
| rad-dino | 16 | qsvm_bal_b0.25 | 0.551 | 0.565 | -0.014 | 3/0/7 | 0.932 | 0.139 | full:logreg=10 |

## QSVM vs best classical, candset=pca, selection=cv

delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.

| encoder | q | qsvm | QSVM F1 | best classical F1 | delta | W/T/L | p1 | p2 | picks |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | qsvm_bal | 0.506 | 0.496 | +0.010 | 8/0/2 | 0.018 | 0.035 | pca:svm_rbf=6 pca:logreg=3 pca:hgb=1 |
| medsiglip-448-v2 | 4 | qsvm_bal_b0.25 | 0.508 | 0.496 | +0.012 | 7/0/3 | 0.089 | 0.178 | pca:svm_rbf=6 pca:logreg=3 pca:hgb=1 |
| medsiglip-448-v2 | 8 | qsvm_bal | 0.523 | 0.533 | -0.011 | 3/0/7 | 0.899 | 0.203 | pca:svm_rbf=5 pca:mlp=3 pca:logreg=2 |
| medsiglip-448-v2 | 8 | qsvm_bal_b0.25 | 0.523 | 0.533 | -0.010 | 3/0/7 | 0.979 | 0.043 | pca:svm_rbf=5 pca:mlp=3 pca:logreg=2 |
| medsiglip-448-v2 | 16 | qsvm_bal | 0.550 | 0.566 | -0.016 | 3/0/7 | 0.950 | 0.102 | pca:logreg=5 pca:svm_rbf=4 pca:mlp=1 |
| medsiglip-448-v2 | 16 | qsvm_bal_b0.25 | 0.566 | 0.566 | +0.001 | 5/0/5 | 0.425 | 0.850 | pca:logreg=5 pca:svm_rbf=4 pca:mlp=1 |
| rad-dino | 4 | qsvm_bal | 0.522 | 0.525 | -0.003 | 3/0/7 | 0.746 | 0.510 | pca:svm_rbf=7 pca:hgb=1 pca:logreg=1 pca:mlp=1 |
| rad-dino | 4 | qsvm_bal_b0.25 | 0.515 | 0.525 | -0.010 | 2/0/8 | 0.912 | 0.178 | pca:svm_rbf=7 pca:hgb=1 pca:logreg=1 pca:mlp=1 |
| rad-dino | 8 | qsvm_bal | 0.539 | 0.528 | +0.011 | 8/0/2 | 0.021 | 0.043 | pca:svm_rbf=6 pca:logreg=4 |
| rad-dino | 8 | qsvm_bal_b0.25 | 0.529 | 0.528 | +0.001 | 7/0/3 | 0.411 | 0.822 | pca:svm_rbf=6 pca:logreg=4 |
| rad-dino | 16 | qsvm_bal | 0.557 | 0.547 | +0.010 | 6/0/4 | 0.144 | 0.287 | pca:svm_rbf=6 pca:mlp=2 pca:logreg=2 |
| rad-dino | 16 | qsvm_bal_b0.25 | 0.551 | 0.547 | +0.004 | 6/1/3 | 0.225 | 0.449 | pca:svm_rbf=6 pca:mlp=2 pca:logreg=2 |

## QSVM vs best classical, candset=full, selection=cv

delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.

| encoder | q | qsvm | QSVM F1 | best classical F1 | delta | W/T/L | p1 | p2 | picks |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | qsvm_bal | 0.506 | 0.584 | -0.078 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 4 | qsvm_bal_b0.25 | 0.508 | 0.584 | -0.076 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 8 | qsvm_bal | 0.523 | 0.584 | -0.061 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 8 | qsvm_bal_b0.25 | 0.523 | 0.584 | -0.060 | 0/0/10 | 1.000 | 0.002 | full:logreg=10 |
| medsiglip-448-v2 | 16 | qsvm_bal | 0.550 | 0.584 | -0.034 | 2/0/8 | 0.991 | 0.020 | full:logreg=10 |
| medsiglip-448-v2 | 16 | qsvm_bal_b0.25 | 0.566 | 0.584 | -0.017 | 3/0/7 | 0.984 | 0.033 | full:logreg=10 |
| rad-dino | 4 | qsvm_bal | 0.522 | 0.565 | -0.043 | 1/0/9 | 0.999 | 0.004 | full:logreg=10 |
| rad-dino | 4 | qsvm_bal_b0.25 | 0.515 | 0.565 | -0.050 | 1/0/9 | 0.998 | 0.006 | full:logreg=10 |
| rad-dino | 8 | qsvm_bal | 0.539 | 0.565 | -0.026 | 2/0/8 | 0.986 | 0.029 | full:logreg=10 |
| rad-dino | 8 | qsvm_bal_b0.25 | 0.529 | 0.565 | -0.036 | 2/0/8 | 0.989 | 0.023 | full:logreg=10 |
| rad-dino | 16 | qsvm_bal | 0.557 | 0.565 | -0.008 | 4/1/5 | 0.736 | 0.531 | full:logreg=10 |
| rad-dino | 16 | qsvm_bal_b0.25 | 0.551 | 0.565 | -0.014 | 3/0/7 | 0.932 | 0.139 | full:logreg=10 |

## QSVM vs best classical, candset=pooled, selection=oracle (ORACLE: best by test)

delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.

| encoder | q | qsvm | QSVM F1 | best classical F1 | delta | W/T/L | p1 | p2 | picks |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | qsvm_bal | 0.506 | 0.591 | -0.085 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 4 | qsvm_bal_b0.25 | 0.508 | 0.591 | -0.083 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 8 | qsvm_bal | 0.523 | 0.592 | -0.069 | 0/0/10 | 1.000 | 0.002 | full:logreg=6 full:svm_rbf=2 full:hgb=1 pca:svm_rbf=1 |
| medsiglip-448-v2 | 8 | qsvm_bal_b0.25 | 0.523 | 0.592 | -0.068 | 0/0/10 | 1.000 | 0.002 | full:logreg=6 full:svm_rbf=2 full:hgb=1 pca:svm_rbf=1 |
| medsiglip-448-v2 | 16 | qsvm_bal | 0.550 | 0.594 | -0.045 | 1/0/9 | 0.999 | 0.004 | full:logreg=5 full:svm_rbf=2 full:hgb=1 pca:logreg=1 pca:svm_rbf=1 |
| medsiglip-448-v2 | 16 | qsvm_bal_b0.25 | 0.566 | 0.594 | -0.028 | 0/1/9 | 1.000 | 0.004 | full:logreg=5 full:svm_rbf=2 full:hgb=1 pca:logreg=1 pca:svm_rbf=1 |
| rad-dino | 4 | qsvm_bal | 0.522 | 0.572 | -0.050 | 0/0/10 | 1.000 | 0.002 | full:logreg=6 pca:hgb=1 pca:svm_rbf=1 full:svm_rbf=1 full:hgb=1 |
| rad-dino | 4 | qsvm_bal_b0.25 | 0.515 | 0.572 | -0.057 | 0/0/10 | 1.000 | 0.002 | full:logreg=6 pca:hgb=1 pca:svm_rbf=1 full:svm_rbf=1 full:hgb=1 |
| rad-dino | 8 | qsvm_bal | 0.539 | 0.574 | -0.035 | 1/0/9 | 0.999 | 0.004 | full:logreg=4 pca:mlp=2 full:hgb=1 pca:hgb=1 full:svm_rbf=1 pca:logreg=1 |
| rad-dino | 8 | qsvm_bal_b0.25 | 0.529 | 0.574 | -0.045 | 1/0/9 | 0.999 | 0.004 | full:logreg=4 pca:mlp=2 full:hgb=1 pca:hgb=1 full:svm_rbf=1 pca:logreg=1 |
| rad-dino | 16 | qsvm_bal | 0.557 | 0.575 | -0.018 | 2/0/8 | 0.927 | 0.148 | pca:svm_rbf=3 full:logreg=3 pca:hgb=1 pca:logreg=1 full:svm_rbf=1 pca:mlp=1 |
| rad-dino | 16 | qsvm_bal_b0.25 | 0.551 | 0.575 | -0.024 | 1/0/9 | 0.996 | 0.010 | pca:svm_rbf=3 full:logreg=3 pca:hgb=1 pca:logreg=1 full:svm_rbf=1 pca:mlp=1 |

## QSVM vs best classical, candset=pca, selection=oracle (ORACLE: best by test)

delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.

| encoder | q | qsvm | QSVM F1 | best classical F1 | delta | W/T/L | p1 | p2 | picks |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | qsvm_bal | 0.506 | 0.524 | -0.018 | 1/0/9 | 0.988 | 0.025 | pca:svm_rbf=3 pca:logreg=3 pca:rf=2 pca:hgb=1 pca:mlp=1 |
| medsiglip-448-v2 | 4 | qsvm_bal_b0.25 | 0.508 | 0.524 | -0.016 | 2/0/8 | 0.997 | 0.008 | pca:svm_rbf=3 pca:logreg=3 pca:rf=2 pca:hgb=1 pca:mlp=1 |
| medsiglip-448-v2 | 8 | qsvm_bal | 0.523 | 0.546 | -0.023 | 1/0/9 | 0.999 | 0.004 | pca:svm_rbf=4 pca:logreg=2 pca:mlp=2 pca:hgb=2 |
| medsiglip-448-v2 | 8 | qsvm_bal_b0.25 | 0.523 | 0.546 | -0.022 | 0/0/10 | 1.000 | 0.002 | pca:svm_rbf=4 pca:logreg=2 pca:mlp=2 pca:hgb=2 |
| medsiglip-448-v2 | 16 | qsvm_bal | 0.550 | 0.575 | -0.026 | 1/0/9 | 0.998 | 0.006 | pca:svm_rbf=5 pca:mlp=3 pca:logreg=2 |
| medsiglip-448-v2 | 16 | qsvm_bal_b0.25 | 0.566 | 0.575 | -0.009 | 2/1/7 | 0.977 | 0.051 | pca:svm_rbf=5 pca:mlp=3 pca:logreg=2 |
| rad-dino | 4 | qsvm_bal | 0.522 | 0.539 | -0.017 | 2/0/8 | 0.983 | 0.035 | pca:svm_rbf=6 pca:hgb=2 pca:logreg=1 pca:mlp=1 |
| rad-dino | 4 | qsvm_bal_b0.25 | 0.515 | 0.539 | -0.024 | 1/0/9 | 0.998 | 0.006 | pca:svm_rbf=6 pca:hgb=2 pca:logreg=1 pca:mlp=1 |
| rad-dino | 8 | qsvm_bal | 0.539 | 0.549 | -0.010 | 3/0/7 | 0.905 | 0.191 | pca:mlp=4 pca:hgb=2 pca:logreg=2 pca:rf=1 pca:svm_rbf=1 |
| rad-dino | 8 | qsvm_bal_b0.25 | 0.529 | 0.549 | -0.020 | 3/0/7 | 0.988 | 0.025 | pca:mlp=4 pca:hgb=2 pca:logreg=2 pca:rf=1 pca:svm_rbf=1 |
| rad-dino | 16 | qsvm_bal | 0.557 | 0.563 | -0.006 | 3/0/7 | 0.716 | 0.570 | pca:svm_rbf=4 pca:mlp=3 pca:logreg=2 pca:hgb=1 |
| rad-dino | 16 | qsvm_bal_b0.25 | 0.551 | 0.563 | -0.011 | 1/0/9 | 0.990 | 0.021 | pca:svm_rbf=4 pca:mlp=3 pca:logreg=2 pca:hgb=1 |

## QSVM vs best classical, candset=full, selection=oracle (ORACLE: best by test)

delta = QSVM - best classical; W/T/L over 10 seeds; p1 one-sided (QSVM > classical), p2 two-sided exact sign-flip.

| encoder | q | qsvm | QSVM F1 | best classical F1 | delta | W/T/L | p1 | p2 | picks |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | qsvm_bal | 0.506 | 0.591 | -0.085 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 4 | qsvm_bal_b0.25 | 0.508 | 0.591 | -0.083 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 8 | qsvm_bal | 0.523 | 0.591 | -0.068 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 8 | qsvm_bal_b0.25 | 0.523 | 0.591 | -0.068 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 16 | qsvm_bal | 0.550 | 0.591 | -0.041 | 2/0/8 | 0.997 | 0.008 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| medsiglip-448-v2 | 16 | qsvm_bal_b0.25 | 0.566 | 0.591 | -0.025 | 2/0/8 | 0.993 | 0.016 | full:logreg=7 full:svm_rbf=2 full:hgb=1 |
| rad-dino | 4 | qsvm_bal | 0.522 | 0.569 | -0.047 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:hgb=2 full:svm_rbf=1 |
| rad-dino | 4 | qsvm_bal_b0.25 | 0.515 | 0.569 | -0.054 | 0/0/10 | 1.000 | 0.002 | full:logreg=7 full:hgb=2 full:svm_rbf=1 |
| rad-dino | 8 | qsvm_bal | 0.539 | 0.569 | -0.030 | 2/0/8 | 0.994 | 0.014 | full:logreg=7 full:hgb=2 full:svm_rbf=1 |
| rad-dino | 8 | qsvm_bal_b0.25 | 0.529 | 0.569 | -0.040 | 2/0/8 | 0.996 | 0.010 | full:logreg=7 full:hgb=2 full:svm_rbf=1 |
| rad-dino | 16 | qsvm_bal | 0.557 | 0.569 | -0.012 | 3/1/6 | 0.832 | 0.340 | full:logreg=7 full:hgb=2 full:svm_rbf=1 |
| rad-dino | 16 | qsvm_bal_b0.25 | 0.551 | 0.569 | -0.018 | 3/0/7 | 0.971 | 0.061 | full:logreg=7 full:hgb=2 full:svm_rbf=1 |

Collapsed classical fits: 0 of 400.
