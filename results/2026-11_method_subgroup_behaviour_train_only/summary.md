# 2026-11_method_subgroup_behaviour_train_only: summary (N4, post hoc, unclipped train-only MinMax)

3240 rows, 6 (encoder, q) cells, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Aggregates only. Mean over seeds and surviving subgroup cells (>= 15 pos and >= 15 neg).

## Surviving seeds per cell (of 10)

| encoder | variable | group | seeds surviving |
|---|---|---|---|
| medsiglip-v2 | age | ge65 | 1 |
| medsiglip-v2 | age | lt65 | 10 |
| medsiglip-v2 | race | nonwhite | 10 |
| medsiglip-v2 | race | white | 10 |
| medsiglip-v2 | sex | F | 10 |
| medsiglip-v2 | sex | M | 10 |
| medsiglip-v2 | view | AP | 10 |
| medsiglip-v2 | view | PA | 10 |
| rad-dino | age | ge65 | 0 |
| rad-dino | age | lt65 | 10 |
| rad-dino | race | nonwhite | 10 |
| rad-dino | race | white | 10 |
| rad-dino | sex | F | 10 |
| rad-dino | sex | M | 10 |
| rad-dino | view | AP | 10 |
| rad-dino | view | PA | 10 |

## Mean subgroup metrics per encoder, q, model

| encoder | q | model | AUC | F1 | TPR | FPR | ECE | overall F1 | overall AUC |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 | 0.642 | 0.508 | 0.597 | 0.375 | 0.086 | 0.506 | 0.665 |
| medsiglip-v2 | 4 | qsvm_b0.25 | 0.652 | 0.510 | 0.609 | 0.386 | 0.087 | 0.508 | 0.674 |
| medsiglip-v2 | 4 | linear | 0.650 | 0.514 | 0.626 | 0.400 | 0.088 | 0.512 | 0.672 |
| medsiglip-v2 | 4 | rbf | 0.639 | 0.501 | 0.581 | 0.367 | 0.099 | 0.498 | 0.660 |
| medsiglip-v2 | 4 | rbf_cv | 0.650 | 0.503 | 0.605 | 0.397 | 0.094 | 0.501 | 0.671 |
| medsiglip-v2 | 4 | rbf_x4 | 0.625 | 0.480 | 0.557 | 0.378 | 0.131 | 0.476 | 0.645 |
| medsiglip-v2 | 8 | qsvm_b1 | 0.670 | 0.523 | 0.635 | 0.399 | 0.107 | 0.522 | 0.697 |
| medsiglip-v2 | 8 | qsvm_b0.25 | 0.682 | 0.523 | 0.621 | 0.381 | 0.094 | 0.522 | 0.709 |
| medsiglip-v2 | 8 | linear | 0.680 | 0.528 | 0.638 | 0.395 | 0.097 | 0.526 | 0.708 |
| medsiglip-v2 | 8 | rbf | 0.666 | 0.529 | 0.643 | 0.395 | 0.117 | 0.527 | 0.693 |
| medsiglip-v2 | 8 | rbf_cv | 0.679 | 0.530 | 0.643 | 0.390 | 0.100 | 0.530 | 0.705 |
| medsiglip-v2 | 8 | rbf_x4 | 0.654 | 0.510 | 0.582 | 0.350 | 0.188 | 0.507 | 0.676 |
| medsiglip-v2 | 16 | qsvm_b1 | 0.702 | 0.550 | 0.649 | 0.359 | 0.154 | 0.546 | 0.729 |
| medsiglip-v2 | 16 | qsvm_b0.25 | 0.719 | 0.568 | 0.672 | 0.355 | 0.093 | 0.566 | 0.747 |
| medsiglip-v2 | 16 | linear | 0.720 | 0.565 | 0.669 | 0.357 | 0.097 | 0.563 | 0.748 |
| medsiglip-v2 | 16 | rbf | 0.705 | 0.558 | 0.677 | 0.380 | 0.138 | 0.555 | 0.732 |
| medsiglip-v2 | 16 | rbf_cv | 0.718 | 0.568 | 0.676 | 0.359 | 0.099 | 0.567 | 0.746 |
| medsiglip-v2 | 16 | rbf_x4 | 0.679 | 0.467 | 0.447 | 0.230 | 0.259 | 0.472 | 0.704 |
| rad-dino | 4 | qsvm_b1 | 0.665 | 0.525 | 0.626 | 0.385 | 0.089 | 0.522 | 0.690 |
| rad-dino | 4 | qsvm_b0.25 | 0.671 | 0.516 | 0.605 | 0.375 | 0.090 | 0.515 | 0.694 |
| rad-dino | 4 | linear | 0.670 | 0.515 | 0.605 | 0.378 | 0.088 | 0.513 | 0.694 |
| rad-dino | 4 | rbf | 0.663 | 0.538 | 0.646 | 0.387 | 0.086 | 0.533 | 0.688 |
| rad-dino | 4 | rbf_cv | 0.665 | 0.530 | 0.646 | 0.402 | 0.085 | 0.526 | 0.689 |
| rad-dino | 4 | rbf_x4 | 0.647 | 0.519 | 0.611 | 0.376 | 0.108 | 0.514 | 0.673 |
| rad-dino | 8 | qsvm_b1 | 0.683 | 0.542 | 0.654 | 0.387 | 0.102 | 0.539 | 0.709 |
| rad-dino | 8 | qsvm_b0.25 | 0.683 | 0.529 | 0.617 | 0.364 | 0.093 | 0.529 | 0.708 |
| rad-dino | 8 | linear | 0.682 | 0.525 | 0.611 | 0.364 | 0.092 | 0.524 | 0.708 |
| rad-dino | 8 | rbf | 0.679 | 0.540 | 0.648 | 0.384 | 0.106 | 0.536 | 0.705 |
| rad-dino | 8 | rbf_cv | 0.678 | 0.535 | 0.641 | 0.384 | 0.098 | 0.531 | 0.704 |
| rad-dino | 8 | rbf_x4 | 0.662 | 0.532 | 0.614 | 0.355 | 0.161 | 0.527 | 0.685 |
| rad-dino | 16 | qsvm_b1 | 0.698 | 0.560 | 0.679 | 0.384 | 0.138 | 0.556 | 0.724 |
| rad-dino | 16 | qsvm_b0.25 | 0.694 | 0.551 | 0.672 | 0.392 | 0.095 | 0.549 | 0.721 |
| rad-dino | 16 | linear | 0.693 | 0.551 | 0.666 | 0.384 | 0.099 | 0.549 | 0.720 |
| rad-dino | 16 | rbf | 0.699 | 0.562 | 0.693 | 0.397 | 0.121 | 0.558 | 0.728 |
| rad-dino | 16 | rbf_cv | 0.697 | 0.561 | 0.686 | 0.392 | 0.101 | 0.558 | 0.723 |
| rad-dino | 16 | rbf_x4 | 0.687 | 0.532 | 0.593 | 0.323 | 0.211 | 0.529 | 0.711 |

## Pre-registered: AUC worst-group gap, QSVM(b1) minus classical

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.1494 | 0.1514 | -0.0020 | 0.374 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.0623 | 0.0722 | -0.0099 | 0.083 | 0.249 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.0672 | 0.0574 | +0.0098 | 0.910 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.0783 | 0.0772 | +0.0012 | 0.542 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1494 | 0.1469 | +0.0025 | 0.693 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.0623 | 0.0704 | -0.0081 | 0.198 | 0.381 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.0672 | 0.0771 | -0.0099 | 0.046 | 0.138 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.0783 | 0.0865 | -0.0082 | 0.190 | 0.381 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.1728 | 0.1718 | +0.0011 | 0.562 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.0698 | 0.0754 | -0.0056 | 0.304 | 0.911 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.0752 | 0.0662 | +0.0090 | 0.805 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.0631 | 0.0623 | +0.0008 | 0.533 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.1728 | 0.1665 | +0.0063 | 0.976 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.0698 | 0.0695 | +0.0003 | 0.564 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.0752 | 0.0746 | +0.0006 | 0.613 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.0631 | 0.0691 | -0.0060 | 0.215 | 0.645 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.1954 | 0.1928 | +0.0027 | 0.602 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.0823 | 0.0679 | +0.0144 | 0.770 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.0759 | 0.0736 | +0.0023 | 0.553 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.0733 | 0.0495 | +0.0238 | 0.920 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1954 | 0.2037 | -0.0083 | 0.005 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.0823 | 0.0848 | -0.0025 | 0.203 | 0.609 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.0759 | 0.0774 | -0.0015 | 0.372 | 0.744 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.0733 | 0.0707 | +0.0026 | 0.737 | 0.744 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.1511 | 0.1466 | +0.0044 | 0.834 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.1088 | 0.1000 | +0.0089 | 0.916 | 1.000 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.0463 | 0.0388 | +0.0075 | 0.884 | 1.000 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.0583 | 0.0654 | -0.0071 | 0.145 | 0.434 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1511 | 0.1529 | -0.0018 | 0.354 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.1088 | 0.1105 | -0.0016 | 0.334 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.0463 | 0.0412 | +0.0051 | 0.687 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.0583 | 0.0499 | +0.0084 | 0.881 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.1644 | 0.1649 | -0.0005 | 0.467 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.1129 | 0.0951 | +0.0178 | 0.976 | 0.976 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.0401 | 0.0439 | -0.0038 | 0.162 | 0.486 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.0563 | 0.0632 | -0.0069 | 0.170 | 0.486 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.1644 | 0.1606 | +0.0038 | 0.958 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.1129 | 0.1098 | +0.0031 | 0.913 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.0401 | 0.0437 | -0.0036 | 0.068 | 0.205 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.0563 | 0.0562 | +0.0001 | 0.509 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.1777 | 0.1768 | +0.0009 | 0.545 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.0970 | 0.0983 | -0.0014 | 0.462 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.0672 | 0.0598 | +0.0075 | 0.664 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.0651 | 0.0701 | -0.0049 | 0.368 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1777 | 0.1900 | -0.0123 | 0.040 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.0970 | 0.1088 | -0.0118 | 0.042 | 0.126 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.0672 | 0.0677 | -0.0004 | 0.455 | 0.910 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.0651 | 0.0631 | +0.0021 | 0.679 | 0.910 |

## Macro AUC, QSVM(b1) minus classical

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.6421 | 0.6499 | -0.0078 | 0.211 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.6590 | 0.6676 | -0.0086 | 0.170 | 0.510 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.6647 | 0.6716 | -0.0069 | 0.246 | 0.510 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.6415 | 0.6492 | -0.0077 | 0.270 | 0.510 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.6421 | 0.6397 | +0.0024 | 0.400 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.6590 | 0.6525 | +0.0065 | 0.074 | 0.223 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.6647 | 0.6614 | +0.0033 | 0.207 | 0.414 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.6415 | 0.6394 | +0.0021 | 0.436 | 0.436 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.6702 | 0.6802 | -0.0099 | 0.166 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.6897 | 0.7003 | -0.0106 | 0.172 | 0.344 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.6933 | 0.7049 | -0.0115 | 0.076 | 0.229 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.6742 | 0.6862 | -0.0120 | 0.184 | 0.344 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.6702 | 0.6664 | +0.0038 | 0.090 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.6897 | 0.6853 | +0.0044 | 0.049 | 0.135 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.6933 | 0.6897 | +0.0036 | 0.211 | 0.211 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.6742 | 0.6692 | +0.0050 | 0.045 | 0.135 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.7020 | 0.7193 | -0.0172 | 0.008 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.7192 | 0.7393 | -0.0201 | 0.004 | 0.008 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.7272 | 0.7472 | -0.0200 | 0.002 | 0.006 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.7108 | 0.7307 | -0.0199 | 0.014 | 0.014 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.7020 | 0.7043 | -0.0023 | 0.045 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.7192 | 0.7218 | -0.0025 | 0.184 | 0.184 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.7272 | 0.7311 | -0.0039 | 0.004 | 0.012 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.7108 | 0.7143 | -0.0035 | 0.010 | 0.020 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.6650 | 0.6704 | -0.0053 | 0.082 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.6792 | 0.6824 | -0.0032 | 0.340 | 0.582 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.6878 | 0.6911 | -0.0033 | 0.291 | 0.582 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.6616 | 0.6705 | -0.0089 | 0.018 | 0.053 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.6650 | 0.6630 | +0.0020 | 0.363 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.6792 | 0.6781 | +0.0011 | 0.703 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.6878 | 0.6862 | +0.0015 | 0.568 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.6616 | 0.6582 | +0.0033 | 0.240 | 0.721 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.6825 | 0.6823 | +0.0003 | 0.953 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.6969 | 0.6973 | -0.0004 | 0.930 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.7057 | 0.7059 | -0.0002 | 0.971 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.6836 | 0.6855 | -0.0018 | 0.754 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.6825 | 0.6791 | +0.0034 | 0.154 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.6969 | 0.6938 | +0.0031 | 0.229 | 0.355 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.7057 | 0.7023 | +0.0034 | 0.178 | 0.355 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.6836 | 0.6789 | +0.0047 | 0.080 | 0.240 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.6979 | 0.6931 | +0.0048 | 0.494 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.7108 | 0.7065 | +0.0043 | 0.541 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.7242 | 0.7201 | +0.0041 | 0.494 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.7017 | 0.7003 | +0.0014 | 0.848 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.6979 | 0.6993 | -0.0014 | 0.586 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.7108 | 0.7105 | +0.0003 | 0.914 | 0.914 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.7242 | 0.7277 | -0.0035 | 0.166 | 0.498 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.7017 | 0.7055 | -0.0038 | 0.211 | 0.498 |

## ECE gap, QSVM(b1) minus classical

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.1037 | 0.1077 | -0.0039 | 0.566 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.0449 | 0.0346 | +0.0103 | 0.275 | 0.551 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.0210 | 0.0249 | -0.0038 | 0.523 | 0.551 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.0301 | 0.0423 | -0.0122 | 0.158 | 0.475 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1037 | 0.1224 | -0.0187 | 0.025 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.0449 | 0.0733 | -0.0284 | 0.012 | 0.035 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.0210 | 0.0351 | -0.0141 | 0.094 | 0.094 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.0301 | 0.0397 | -0.0096 | 0.014 | 0.035 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.1120 | 0.0988 | +0.0131 | 0.082 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.0577 | 0.0431 | +0.0146 | 0.357 | 0.688 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.0438 | 0.0267 | +0.0170 | 0.213 | 0.639 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.0245 | 0.0364 | -0.0119 | 0.344 | 0.688 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.1120 | 0.0972 | +0.0148 | 0.047 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.0577 | 0.0499 | +0.0079 | 0.340 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.0438 | 0.0412 | +0.0026 | 0.803 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.0245 | 0.0240 | +0.0004 | 0.939 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.1148 | 0.0994 | +0.0153 | 0.410 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.0534 | 0.0488 | +0.0045 | 0.822 | 0.822 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.0446 | 0.0218 | +0.0228 | 0.117 | 0.352 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.0293 | 0.0405 | -0.0112 | 0.316 | 0.633 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1148 | 0.1112 | +0.0036 | 0.627 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.0534 | 0.0666 | -0.0132 | 0.287 | 0.861 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.0446 | 0.0440 | +0.0006 | 0.914 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.0293 | 0.0302 | -0.0008 | 0.863 | 1.000 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.1220 | 0.1255 | -0.0034 | 0.697 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.0500 | 0.0422 | +0.0078 | 0.582 | 0.697 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.0204 | 0.0290 | -0.0086 | 0.250 | 0.697 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.0317 | 0.0447 | -0.0130 | 0.232 | 0.697 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1220 | 0.1215 | +0.0005 | 0.914 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.0500 | 0.0530 | -0.0030 | 0.746 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.0204 | 0.0191 | +0.0012 | 0.881 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.0317 | 0.0295 | +0.0022 | 0.707 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.0926 | 0.1155 | -0.0230 | 0.008 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.0498 | 0.0490 | +0.0008 | 0.928 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.0263 | 0.0275 | -0.0012 | 0.873 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.0419 | 0.0306 | +0.0113 | 0.322 | 0.967 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.0926 | 0.1011 | -0.0085 | 0.215 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.0498 | 0.0495 | +0.0003 | 0.975 | 0.975 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.0263 | 0.0314 | -0.0051 | 0.475 | 0.949 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.0419 | 0.0242 | +0.0177 | 0.027 | 0.082 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.1186 | 0.1039 | +0.0147 | 0.137 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.0786 | 0.0432 | +0.0354 | 0.055 | 0.164 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.0345 | 0.0296 | +0.0049 | 0.709 | 0.709 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.0370 | 0.0515 | -0.0144 | 0.105 | 0.211 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1186 | 0.1091 | +0.0095 | 0.172 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.0786 | 0.0718 | +0.0068 | 0.469 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.0345 | 0.0416 | -0.0071 | 0.457 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.0370 | 0.0450 | -0.0080 | 0.383 | 1.000 |

## F1 gap, QSVM(b1) minus classical

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.2553 | 0.2627 | -0.0074 | 0.510 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.0804 | 0.0739 | +0.0065 | 0.611 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.0572 | 0.0624 | -0.0053 | 0.629 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.2406 | 0.2334 | +0.0072 | 0.486 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.2553 | 0.2571 | -0.0019 | 0.904 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.0804 | 0.0741 | +0.0063 | 0.666 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.0572 | 0.0576 | -0.0004 | 0.949 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.2406 | 0.2452 | -0.0046 | 0.754 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.2695 | 0.2527 | +0.0168 | 0.225 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.0633 | 0.0691 | -0.0059 | 0.713 | 0.713 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.0682 | 0.0472 | +0.0209 | 0.029 | 0.088 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.2472 | 0.2163 | +0.0309 | 0.125 | 0.250 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.2695 | 0.2643 | +0.0052 | 0.402 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.0633 | 0.0722 | -0.0089 | 0.207 | 0.621 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.0682 | 0.0637 | +0.0045 | 0.592 | 0.887 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.2472 | 0.2420 | +0.0052 | 0.443 | 0.887 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.2247 | 0.2242 | +0.0005 | 0.979 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.0579 | 0.0776 | -0.0197 | 0.238 | 0.668 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.0515 | 0.0605 | -0.0090 | 0.605 | 0.668 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.2015 | 0.1716 | +0.0299 | 0.223 | 0.668 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.2247 | 0.2177 | +0.0070 | 0.676 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.0579 | 0.0739 | -0.0160 | 0.061 | 0.123 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.0515 | 0.0420 | +0.0095 | 0.268 | 0.268 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.2015 | 0.1739 | +0.0276 | 0.041 | 0.123 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.2427 | 0.2659 | -0.0232 | 0.016 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.0800 | 0.0817 | -0.0017 | 0.994 | 0.994 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.0825 | 0.0691 | +0.0135 | 0.297 | 0.594 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.2187 | 0.2507 | -0.0320 | 0.014 | 0.041 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.2427 | 0.2281 | +0.0146 | 0.254 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.0800 | 0.0725 | +0.0076 | 0.463 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.0825 | 0.0886 | -0.0061 | 0.594 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.2187 | 0.2068 | +0.0119 | 0.582 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.2493 | 0.2628 | -0.0135 | 0.449 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.0852 | 0.0780 | +0.0072 | 0.512 | 0.738 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.0873 | 0.0730 | +0.0144 | 0.369 | 0.738 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.2306 | 0.2555 | -0.0249 | 0.174 | 0.521 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.2493 | 0.2499 | -0.0006 | 0.973 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.0852 | 0.0805 | +0.0047 | 0.566 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.0873 | 0.0780 | +0.0093 | 0.373 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.2306 | 0.2269 | +0.0038 | 0.799 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.2367 | 0.2460 | -0.0093 | 0.578 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.1039 | 0.0852 | +0.0187 | 0.209 | 0.574 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.0602 | 0.0709 | -0.0107 | 0.309 | 0.574 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.2098 | 0.2337 | -0.0239 | 0.191 | 0.574 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.2367 | 0.2319 | +0.0048 | 0.561 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.1039 | 0.1063 | -0.0024 | 0.654 | 0.953 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.0602 | 0.0727 | -0.0124 | 0.242 | 0.727 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.2098 | 0.2016 | +0.0082 | 0.477 | 0.953 |

## Pre-registered decision

| q | variable | medsiglip-v2 vs rbf | medsiglip-v2 vs linear | rad-dino vs rbf | rad-dino vs linear | meets |
|---|---|---|---|---|---|---|
| 4 | sex | -0.010 (p 0.138) | +0.010 (p 1.000) | +0.005 (p 1.000) | +0.007 (p 1.000) | no |
| 4 | age | n/a | n/a | n/a | n/a | no |
| 4 | race | -0.008 (p 0.381) | -0.010 (p 0.249) | -0.002 (p 1.000) | +0.009 (p 1.000) | no |
| 4 | view | -0.008 (p 0.381) | +0.001 (p 1.000) | +0.008 (p 1.000) | -0.007 (p 0.434) | no |
| 8 | sex | +0.001 (p 1.000) | +0.009 (p 1.000) | -0.004 (p 0.205) | -0.004 (p 0.486) | no |
| 8 | age | n/a | n/a | n/a | n/a | no |
| 8 | race | +0.000 (p 1.000) | -0.006 (p 0.911) | +0.003 (p 1.000) | +0.018 (p 0.976) | no |
| 8 | view | -0.006 (p 0.645) | +0.001 (p 1.000) | +0.000 (p 1.000) | -0.007 (p 0.486) | no |
| 16 | sex | -0.001 (p 0.744) | +0.002 (p 1.000) | -0.000 (p 0.910) | +0.007 (p 1.000) | no |
| 16 | age | n/a | n/a | n/a | n/a | no |
| 16 | race | -0.003 (p 0.609) | +0.014 (p 1.000) | -0.012 (p 0.126) | -0.001 (p 1.000) | no |
| 16 | view | +0.003 (p 0.744) | +0.024 (p 1.000) | +0.002 (p 0.910) | -0.005 (p 1.000) | no |

**Cells meeting the pre-registered question: 0 of 12.**

