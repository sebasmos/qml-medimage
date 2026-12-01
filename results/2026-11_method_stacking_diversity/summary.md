# 2026-11_method_stacking_diversity: summary

800 result rows, 8 cells, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Test split, positive = Private, all means over seeds; p = two-sided exact sign-flip (nominal, no multiplicity correction).

## Mean test F1 (AUC) per cell: base models and stacks

| encoder | q | qsvm_b1 | qsvm_b025 | svm_linear | svm_rbf | logreg | svm_rbf4 | stack_cl | stack_q1 | stack_q025 | stack_rbf4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.506 (0.665) | 0.508 (0.674) | 0.512 (0.672) | 0.498 (0.660) | 0.508 (0.671) | 0.476 (0.645) | 0.503 (0.669) | 0.500 (0.669) | 0.503 (0.670) | 0.504 (0.667) |
| medsiglip-448-v2 | 8 | 0.523 (0.697) | 0.523 (0.709) | 0.526 (0.708) | 0.527 (0.693) | 0.524 (0.707) | 0.508 (0.677) | 0.530 (0.707) | 0.529 (0.707) | 0.528 (0.707) | 0.527 (0.708) |
| medsiglip-448-v2 | 11 | 0.549 (0.729) | 0.559 (0.743) | 0.561 (0.744) | 0.553 (0.730) | 0.558 (0.744) | 0.513 (0.701) | 0.565 (0.743) | 0.566 (0.744) | 0.565 (0.743) | 0.562 (0.743) |
| medsiglip-448-v2 | 16 | 0.550 (0.729) | 0.566 (0.747) | 0.564 (0.748) | 0.554 (0.733) | 0.568 (0.750) | 0.472 (0.705) | 0.565 (0.747) | 0.564 (0.747) | 0.567 (0.748) | 0.563 (0.748) |
| rad-dino | 4 | 0.522 (0.690) | 0.514 (0.694) | 0.513 (0.694) | 0.533 (0.688) | 0.523 (0.697) | 0.513 (0.674) | 0.527 (0.697) | 0.525 (0.697) | 0.527 (0.697) | 0.531 (0.696) |
| rad-dino | 8 | 0.539 (0.709) | 0.529 (0.708) | 0.525 (0.708) | 0.535 (0.705) | 0.527 (0.709) | 0.526 (0.685) | 0.533 (0.708) | 0.531 (0.708) | 0.531 (0.708) | 0.529 (0.706) |
| rad-dino | 11 | 0.544 (0.712) | 0.532 (0.712) | 0.527 (0.711) | 0.543 (0.715) | 0.532 (0.712) | 0.516 (0.692) | 0.536 (0.717) | 0.534 (0.716) | 0.536 (0.717) | 0.539 (0.715) |
| rad-dino | 16 | 0.557 (0.724) | 0.551 (0.721) | 0.550 (0.720) | 0.558 (0.728) | 0.543 (0.720) | 0.531 (0.711) | 0.566 (0.729) | 0.563 (0.728) | 0.561 (0.730) | 0.561 (0.730) |

## Stacking contrasts (paired over seeds)

### test_f1

| encoder | q | stack vs stack_cl | stack | stack_cl | delta [95% CI] | W/T/L | p |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | stack_q1 | 0.5001 | 0.5033 | -0.0031 [-0.0066, +0.0010] | 2/1/7 | 0.168 |
| medsiglip-448-v2 | 4 | stack_q025 | 0.5027 | 0.5033 | -0.0006 [-0.0063, +0.0048] | 4/3/3 | 0.859 |
| medsiglip-448-v2 | 4 | stack_rbf4 | 0.5043 | 0.5033 | +0.0010 [-0.0072, +0.0091] | 5/1/4 | 0.805 |
| medsiglip-448-v2 | 8 | stack_q1 | 0.5290 | 0.5296 | -0.0006 [-0.0060, +0.0042] | 5/1/4 | 0.816 |
| medsiglip-448-v2 | 8 | stack_q025 | 0.5282 | 0.5296 | -0.0014 [-0.0042, +0.0012] | 2/4/4 | 0.406 |
| medsiglip-448-v2 | 8 | stack_rbf4 | 0.5268 | 0.5296 | -0.0028 [-0.0116, +0.0056] | 5/0/5 | 0.555 |
| medsiglip-448-v2 | 11 | stack_q1 | 0.5656 | 0.5645 | +0.0010 [-0.0042, +0.0080] | 3/2/5 | 0.852 |
| medsiglip-448-v2 | 11 | stack_q025 | 0.5653 | 0.5645 | +0.0007 [-0.0031, +0.0051] | 2/5/3 | 0.812 |
| medsiglip-448-v2 | 11 | stack_rbf4 | 0.5616 | 0.5645 | -0.0029 [-0.0073, +0.0018] | 2/2/6 | 0.250 |
| medsiglip-448-v2 | 16 | stack_q1 | 0.5645 | 0.5651 | -0.0007 [-0.0063, +0.0058] | 3/2/5 | 0.836 |
| medsiglip-448-v2 | 16 | stack_q025 | 0.5673 | 0.5651 | +0.0022 [-0.0019, +0.0064] | 4/5/1 | 0.375 |
| medsiglip-448-v2 | 16 | stack_rbf4 | 0.5631 | 0.5651 | -0.0021 [-0.0061, +0.0018] | 2/4/4 | 0.406 |
| rad-dino | 4 | stack_q1 | 0.5254 | 0.5269 | -0.0015 [-0.0043, +0.0011] | 2/5/3 | 0.375 |
| rad-dino | 4 | stack_q025 | 0.5275 | 0.5269 | +0.0006 [-0.0036, +0.0046] | 3/4/3 | 0.812 |
| rad-dino | 4 | stack_rbf4 | 0.5308 | 0.5269 | +0.0040 [-0.0056, +0.0129] | 6/1/3 | 0.453 |
| rad-dino | 8 | stack_q1 | 0.5308 | 0.5329 | -0.0021 [-0.0053, +0.0013] | 2/3/5 | 0.281 |
| rad-dino | 8 | stack_q025 | 0.5311 | 0.5329 | -0.0018 [-0.0048, +0.0015] | 2/3/5 | 0.312 |
| rad-dino | 8 | stack_rbf4 | 0.5292 | 0.5329 | -0.0036 [-0.0091, +0.0023] | 2/1/7 | 0.230 |
| rad-dino | 11 | stack_q1 | 0.5342 | 0.5361 | -0.0018 [-0.0067, +0.0030] | 3/3/4 | 0.531 |
| rad-dino | 11 | stack_q025 | 0.5355 | 0.5361 | -0.0005 [-0.0028, +0.0015] | 2/5/3 | 0.750 |
| rad-dino | 11 | stack_rbf4 | 0.5395 | 0.5361 | +0.0034 [-0.0049, +0.0135] | 5/0/5 | 0.576 |
| rad-dino | 16 | stack_q1 | 0.5634 | 0.5660 | -0.0026 [-0.0112, +0.0059] | 4/1/5 | 0.586 |
| rad-dino | 16 | stack_q025 | 0.5606 | 0.5660 | -0.0054 [-0.0091, -0.0022] | 0/4/6 | 0.031 |
| rad-dino | 16 | stack_rbf4 | 0.5612 | 0.5660 | -0.0048 [-0.0129, +0.0053] | 3/0/7 | 0.367 |

- stack_q1 vs stack_cl, test_f1: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0014
- stack_q025 vs stack_cl, test_f1: better at p<0.05 in 0 / 8 cells, worse in 1; mean delta -0.0008
- stack_rbf4 vs stack_cl, test_f1: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0010

### test_auc

| encoder | q | stack vs stack_cl | stack | stack_cl | delta [95% CI] | W/T/L | p |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | stack_q1 | 0.6687 | 0.6690 | -0.0003 [-0.0015, +0.0009] | 5/0/5 | 0.723 |
| medsiglip-448-v2 | 4 | stack_q025 | 0.6699 | 0.6690 | +0.0009 [-0.0001, +0.0022] | 7/0/3 | 0.174 |
| medsiglip-448-v2 | 4 | stack_rbf4 | 0.6667 | 0.6690 | -0.0023 [-0.0118, +0.0045] | 7/0/3 | 0.809 |
| medsiglip-448-v2 | 8 | stack_q1 | 0.7073 | 0.7068 | +0.0005 [-0.0008, +0.0017] | 8/0/2 | 0.443 |
| medsiglip-448-v2 | 8 | stack_q025 | 0.7070 | 0.7068 | +0.0002 [-0.0008, +0.0012] | 3/1/6 | 0.789 |
| medsiglip-448-v2 | 8 | stack_rbf4 | 0.7076 | 0.7068 | +0.0008 [-0.0024, +0.0042] | 6/0/4 | 0.676 |
| medsiglip-448-v2 | 11 | stack_q1 | 0.7438 | 0.7433 | +0.0005 [-0.0007, +0.0018] | 6/0/4 | 0.412 |
| medsiglip-448-v2 | 11 | stack_q025 | 0.7428 | 0.7433 | -0.0005 [-0.0014, +0.0003] | 6/0/4 | 0.484 |
| medsiglip-448-v2 | 11 | stack_rbf4 | 0.7428 | 0.7433 | -0.0004 [-0.0014, +0.0005] | 3/0/7 | 0.402 |
| medsiglip-448-v2 | 16 | stack_q1 | 0.7472 | 0.7473 | -0.0001 [-0.0012, +0.0010] | 4/0/6 | 0.787 |
| medsiglip-448-v2 | 16 | stack_q025 | 0.7475 | 0.7473 | +0.0002 [-0.0009, +0.0012] | 5/0/5 | 0.797 |
| medsiglip-448-v2 | 16 | stack_rbf4 | 0.7475 | 0.7473 | +0.0002 [-0.0002, +0.0005] | 5/2/3 | 0.367 |
| rad-dino | 4 | stack_q1 | 0.6969 | 0.6969 | -0.0000 [-0.0004, +0.0003] | 6/0/4 | 0.824 |
| rad-dino | 4 | stack_q025 | 0.6966 | 0.6969 | -0.0003 [-0.0010, +0.0004] | 3/1/6 | 0.418 |
| rad-dino | 4 | stack_rbf4 | 0.6959 | 0.6969 | -0.0011 [-0.0030, +0.0008] | 4/0/6 | 0.334 |
| rad-dino | 8 | stack_q1 | 0.7082 | 0.7085 | -0.0002 [-0.0013, +0.0007] | 6/0/4 | 0.674 |
| rad-dino | 8 | stack_q025 | 0.7083 | 0.7085 | -0.0002 [-0.0008, +0.0005] | 5/0/5 | 0.623 |
| rad-dino | 8 | stack_rbf4 | 0.7063 | 0.7085 | -0.0021 [-0.0051, +0.0007] | 4/0/6 | 0.217 |
| rad-dino | 11 | stack_q1 | 0.7157 | 0.7169 | -0.0012 [-0.0029, +0.0002] | 6/0/4 | 0.234 |
| rad-dino | 11 | stack_q025 | 0.7166 | 0.7169 | -0.0003 [-0.0009, +0.0002] | 4/0/6 | 0.357 |
| rad-dino | 11 | stack_rbf4 | 0.7153 | 0.7169 | -0.0016 [-0.0045, +0.0017] | 3/0/7 | 0.350 |
| rad-dino | 16 | stack_q1 | 0.7284 | 0.7294 | -0.0010 [-0.0024, +0.0004] | 3/0/7 | 0.221 |
| rad-dino | 16 | stack_q025 | 0.7298 | 0.7294 | +0.0004 [-0.0004, +0.0012] | 5/0/5 | 0.363 |
| rad-dino | 16 | stack_rbf4 | 0.7303 | 0.7294 | +0.0009 [-0.0018, +0.0034] | 6/0/4 | 0.529 |

- stack_q1 vs stack_cl, test_auc: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0002
- stack_q025 vs stack_cl, test_auc: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta +0.0000
- stack_rbf4 vs stack_cl, test_auc: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0007

## Diversity: mean over seeds per cell (test split)

### pearson_scores

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.966 | 0.932 | 0.908 | 0.996 | 0.890 | 0.895 | 0.997 | 0.894 | 0.928 | 0.947 |
| medsiglip-448-v2 | 8 | 0.989 | 0.898 | 0.892 | 0.995 | 0.884 | 0.880 | 0.997 | 0.879 | 0.895 | 0.912 |
| medsiglip-448-v2 | 11 | 0.993 | 0.883 | 0.898 | 0.996 | 0.884 | 0.886 | 0.995 | 0.885 | 0.882 | 0.897 |
| medsiglip-448-v2 | 16 | 0.987 | 0.867 | 0.909 | 0.993 | 0.880 | 0.893 | 0.995 | 0.892 | 0.865 | 0.885 |
| rad-dino | 4 | 0.975 | 0.942 | 0.909 | 0.997 | 0.926 | 0.902 | 0.994 | 0.893 | 0.933 | 0.949 |
| rad-dino | 8 | 0.990 | 0.918 | 0.907 | 0.995 | 0.890 | 0.899 | 0.993 | 0.891 | 0.910 | 0.926 |
| rad-dino | 11 | 0.994 | 0.903 | 0.916 | 0.995 | 0.880 | 0.906 | 0.994 | 0.900 | 0.897 | 0.915 |
| rad-dino | 16 | 0.986 | 0.865 | 0.916 | 0.994 | 0.891 | 0.901 | 0.994 | 0.898 | 0.863 | 0.883 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.0898; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0060; cells p<0.05 with delta>0: 4, delta<0: 2 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0118; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.0999; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0045; cells p<0.05 with delta>0: 1, delta<0: 1 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.1364; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

### pearson_errors

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.877 | 0.883 | 0.820 | 0.957 | 0.753 | 0.803 | 0.953 | 0.801 | 0.869 | 0.911 |
| medsiglip-448-v2 | 8 | 0.942 | 0.789 | 0.774 | 0.944 | 0.729 | 0.760 | 0.949 | 0.743 | 0.774 | 0.809 |
| medsiglip-448-v2 | 11 | 0.939 | 0.742 | 0.749 | 0.942 | 0.705 | 0.740 | 0.929 | 0.739 | 0.740 | 0.752 |
| medsiglip-448-v2 | 16 | 0.907 | 0.718 | 0.768 | 0.931 | 0.596 | 0.745 | 0.925 | 0.724 | 0.699 | 0.746 |
| rad-dino | 4 | 0.920 | 0.906 | 0.855 | 0.954 | 0.813 | 0.857 | 0.932 | 0.841 | 0.879 | 0.912 |
| rad-dino | 8 | 0.934 | 0.823 | 0.789 | 0.937 | 0.758 | 0.792 | 0.925 | 0.782 | 0.820 | 0.827 |
| rad-dino | 11 | 0.940 | 0.805 | 0.795 | 0.954 | 0.712 | 0.792 | 0.933 | 0.803 | 0.807 | 0.812 |
| rad-dino | 16 | 0.908 | 0.728 | 0.742 | 0.918 | 0.712 | 0.750 | 0.925 | 0.735 | 0.713 | 0.732 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.1409; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0194; cells p<0.05 with delta>0: 4, delta<0: 1 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0065; cells p<0.05 with delta>0: 1, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.1622; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0578; cells p<0.05 with delta>0: 0, delta<0: 3 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.1574; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

### kappa

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.881 | 0.889 | 0.827 | 0.959 | 0.760 | 0.812 | 0.955 | 0.812 | 0.875 | 0.915 |
| medsiglip-448-v2 | 8 | 0.946 | 0.805 | 0.792 | 0.948 | 0.748 | 0.779 | 0.953 | 0.763 | 0.790 | 0.823 |
| medsiglip-448-v2 | 11 | 0.945 | 0.767 | 0.774 | 0.948 | 0.729 | 0.767 | 0.937 | 0.764 | 0.765 | 0.776 |
| medsiglip-448-v2 | 16 | 0.917 | 0.748 | 0.793 | 0.939 | 0.625 | 0.772 | 0.934 | 0.753 | 0.731 | 0.772 |
| rad-dino | 4 | 0.925 | 0.912 | 0.865 | 0.957 | 0.826 | 0.867 | 0.937 | 0.852 | 0.887 | 0.917 |
| rad-dino | 8 | 0.939 | 0.837 | 0.805 | 0.941 | 0.776 | 0.808 | 0.930 | 0.798 | 0.834 | 0.841 |
| rad-dino | 11 | 0.945 | 0.820 | 0.810 | 0.958 | 0.733 | 0.807 | 0.938 | 0.818 | 0.822 | 0.826 |
| rad-dino | 16 | 0.917 | 0.754 | 0.766 | 0.926 | 0.738 | 0.773 | 0.932 | 0.758 | 0.739 | 0.758 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.1289; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0182; cells p<0.05 with delta>0: 4, delta<0: 1 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0060; cells p<0.05 with delta>0: 1, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.1489; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0563; cells p<0.05 with delta>0: 0, delta<0: 3 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.1501; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

### disagreement

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.056 | 0.054 | 0.083 | 0.020 | 0.114 | 0.091 | 0.022 | 0.092 | 0.061 | 0.041 |
| medsiglip-448-v2 | 8 | 0.026 | 0.096 | 0.101 | 0.025 | 0.122 | 0.108 | 0.023 | 0.116 | 0.103 | 0.086 |
| medsiglip-448-v2 | 11 | 0.027 | 0.113 | 0.109 | 0.025 | 0.129 | 0.113 | 0.030 | 0.114 | 0.114 | 0.109 |
| medsiglip-448-v2 | 16 | 0.040 | 0.122 | 0.101 | 0.029 | 0.175 | 0.111 | 0.032 | 0.120 | 0.130 | 0.110 |
| rad-dino | 4 | 0.037 | 0.043 | 0.066 | 0.021 | 0.085 | 0.065 | 0.031 | 0.072 | 0.055 | 0.040 |
| rad-dino | 8 | 0.030 | 0.079 | 0.095 | 0.029 | 0.108 | 0.093 | 0.034 | 0.098 | 0.081 | 0.077 |
| rad-dino | 11 | 0.027 | 0.088 | 0.093 | 0.021 | 0.129 | 0.094 | 0.030 | 0.089 | 0.088 | 0.085 |
| rad-dino | 16 | 0.041 | 0.121 | 0.115 | 0.036 | 0.127 | 0.112 | 0.033 | 0.119 | 0.128 | 0.119 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells -0.0629; cells p<0.05 with delta>0: 0, delta<0: 8 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells -0.0090; cells p<0.05 with delta>0: 1, delta<0: 4 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells -0.0030; cells p<0.05 with delta>0: 0, delta<0: 1 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells -0.0727; cells p<0.05 with delta>0: 0, delta<0: 8 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells +0.0252; cells p<0.05 with delta>0: 2, delta<0: 0 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells +0.0693; cells p<0.05 with delta>0: 8, delta<0: 0 of 8

### double_fault

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.324 | 0.329 | 0.313 | 0.347 | 0.305 | 0.311 | 0.352 | 0.314 | 0.329 | 0.333 |
| medsiglip-448-v2 | 8 | 0.336 | 0.300 | 0.293 | 0.330 | 0.284 | 0.292 | 0.335 | 0.290 | 0.298 | 0.302 |
| medsiglip-448-v2 | 11 | 0.315 | 0.262 | 0.262 | 0.294 | 0.256 | 0.260 | 0.292 | 0.260 | 0.262 | 0.264 |
| medsiglip-448-v2 | 16 | 0.302 | 0.254 | 0.266 | 0.294 | 0.225 | 0.262 | 0.293 | 0.257 | 0.249 | 0.259 |
| rad-dino | 4 | 0.327 | 0.327 | 0.312 | 0.338 | 0.305 | 0.314 | 0.333 | 0.309 | 0.320 | 0.327 |
| rad-dino | 8 | 0.325 | 0.298 | 0.290 | 0.320 | 0.284 | 0.292 | 0.321 | 0.291 | 0.299 | 0.298 |
| rad-dino | 11 | 0.325 | 0.298 | 0.293 | 0.332 | 0.272 | 0.294 | 0.329 | 0.296 | 0.298 | 0.297 |
| rad-dino | 16 | 0.309 | 0.268 | 0.275 | 0.314 | 0.261 | 0.275 | 0.316 | 0.274 | 0.266 | 0.270 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.0329; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0045; cells p<0.05 with delta>0: 3, delta<0: 1 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0004; cells p<0.05 with delta>0: 1, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.0338; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0135; cells p<0.05 with delta>0: 0, delta<0: 2 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.0370; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

