# 2026-11_method_stacking_diversity_train_only: summary (post hoc, unclipped train-only MinMax)

800 result rows, 8 cells, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Test split, positive = Private, all means over seeds; p = two-sided exact sign-flip (nominal, no multiplicity correction).

## Mean test F1 (AUC) per cell: base models and stacks

| encoder | q | qsvm_b1 | qsvm_b025 | svm_linear | svm_rbf | logreg | svm_rbf4 | stack_cl | stack_q1 | stack_q025 | stack_rbf4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.506 (0.665) | 0.508 (0.674) | 0.512 (0.672) | 0.498 (0.661) | 0.508 (0.671) | 0.476 (0.645) | 0.504 (0.669) | 0.501 (0.669) | 0.503 (0.670) | 0.504 (0.667) |
| medsiglip-448-v2 | 8 | 0.522 (0.697) | 0.522 (0.709) | 0.526 (0.708) | 0.527 (0.693) | 0.524 (0.707) | 0.507 (0.676) | 0.529 (0.707) | 0.530 (0.708) | 0.529 (0.707) | 0.526 (0.708) |
| medsiglip-448-v2 | 11 | 0.549 (0.729) | 0.559 (0.743) | 0.561 (0.744) | 0.553 (0.730) | 0.558 (0.744) | 0.513 (0.701) | 0.565 (0.743) | 0.565 (0.744) | 0.564 (0.743) | 0.562 (0.743) |
| medsiglip-448-v2 | 16 | 0.546 (0.729) | 0.566 (0.747) | 0.563 (0.748) | 0.555 (0.732) | 0.567 (0.750) | 0.472 (0.704) | 0.566 (0.747) | 0.563 (0.747) | 0.566 (0.748) | 0.564 (0.748) |
| rad-dino | 4 | 0.522 (0.690) | 0.515 (0.694) | 0.513 (0.694) | 0.533 (0.688) | 0.523 (0.697) | 0.514 (0.673) | 0.527 (0.697) | 0.525 (0.697) | 0.528 (0.697) | 0.531 (0.696) |
| rad-dino | 8 | 0.539 (0.709) | 0.529 (0.708) | 0.524 (0.708) | 0.536 (0.705) | 0.527 (0.709) | 0.527 (0.685) | 0.533 (0.709) | 0.530 (0.708) | 0.532 (0.708) | 0.531 (0.706) |
| rad-dino | 11 | 0.545 (0.712) | 0.534 (0.712) | 0.527 (0.711) | 0.543 (0.715) | 0.533 (0.712) | 0.517 (0.692) | 0.535 (0.717) | 0.535 (0.716) | 0.535 (0.717) | 0.541 (0.715) |
| rad-dino | 16 | 0.556 (0.724) | 0.548 (0.721) | 0.549 (0.720) | 0.558 (0.728) | 0.542 (0.720) | 0.529 (0.711) | 0.566 (0.730) | 0.563 (0.729) | 0.561 (0.730) | 0.562 (0.730) |

## Stacking contrasts (paired over seeds)

### test_f1

| encoder | q | stack vs stack_cl | stack | stack_cl | delta [95% CI] | W/T/L | p |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | stack_q1 | 0.5007 | 0.5035 | -0.0029 [-0.0061, +0.0010] | 2/0/8 | 0.172 |
| medsiglip-448-v2 | 4 | stack_q025 | 0.5030 | 0.5035 | -0.0005 [-0.0062, +0.0046] | 5/2/3 | 0.859 |
| medsiglip-448-v2 | 4 | stack_rbf4 | 0.5040 | 0.5035 | +0.0005 [-0.0075, +0.0085] | 5/1/4 | 0.898 |
| medsiglip-448-v2 | 8 | stack_q1 | 0.5296 | 0.5293 | +0.0003 [-0.0036, +0.0042] | 4/2/4 | 0.844 |
| medsiglip-448-v2 | 8 | stack_q025 | 0.5285 | 0.5293 | -0.0008 [-0.0030, +0.0012] | 1/6/3 | 0.625 |
| medsiglip-448-v2 | 8 | stack_rbf4 | 0.5260 | 0.5293 | -0.0033 [-0.0109, +0.0038] | 5/0/5 | 0.418 |
| medsiglip-448-v2 | 11 | stack_q1 | 0.5651 | 0.5645 | +0.0005 [-0.0044, +0.0077] | 2/2/6 | 0.930 |
| medsiglip-448-v2 | 11 | stack_q025 | 0.5636 | 0.5645 | -0.0010 [-0.0052, +0.0035] | 1/6/3 | 0.750 |
| medsiglip-448-v2 | 11 | stack_rbf4 | 0.5616 | 0.5645 | -0.0029 [-0.0073, +0.0018] | 2/2/6 | 0.250 |
| medsiglip-448-v2 | 16 | stack_q1 | 0.5631 | 0.5658 | -0.0027 [-0.0085, +0.0041] | 2/1/7 | 0.500 |
| medsiglip-448-v2 | 16 | stack_q025 | 0.5658 | 0.5658 | +0.0001 [-0.0064, +0.0055] | 4/3/3 | 0.984 |
| medsiglip-448-v2 | 16 | stack_rbf4 | 0.5641 | 0.5658 | -0.0017 [-0.0057, +0.0022] | 2/5/3 | 0.500 |
| rad-dino | 4 | stack_q1 | 0.5254 | 0.5266 | -0.0012 [-0.0039, +0.0012] | 2/5/3 | 0.500 |
| rad-dino | 4 | stack_q025 | 0.5277 | 0.5266 | +0.0012 [-0.0031, +0.0051] | 5/2/3 | 0.594 |
| rad-dino | 4 | stack_rbf4 | 0.5311 | 0.5266 | +0.0046 [-0.0047, +0.0134] | 6/1/3 | 0.379 |
| rad-dino | 8 | stack_q1 | 0.5304 | 0.5329 | -0.0025 [-0.0052, +0.0007] | 1/3/6 | 0.156 |
| rad-dino | 8 | stack_q025 | 0.5319 | 0.5329 | -0.0010 [-0.0037, +0.0020] | 2/4/4 | 0.500 |
| rad-dino | 8 | stack_rbf4 | 0.5312 | 0.5329 | -0.0017 [-0.0066, +0.0035] | 3/2/5 | 0.531 |
| rad-dino | 11 | stack_q1 | 0.5353 | 0.5355 | -0.0001 [-0.0048, +0.0041] | 3/4/3 | 0.969 |
| rad-dino | 11 | stack_q025 | 0.5349 | 0.5355 | -0.0005 [-0.0034, +0.0017] | 1/8/1 | 1.000 |
| rad-dino | 11 | stack_rbf4 | 0.5409 | 0.5355 | +0.0054 [-0.0028, +0.0162] | 5/1/4 | 0.375 |
| rad-dino | 16 | stack_q1 | 0.5630 | 0.5661 | -0.0031 [-0.0102, +0.0041] | 4/0/6 | 0.438 |
| rad-dino | 16 | stack_q025 | 0.5612 | 0.5661 | -0.0050 [-0.0082, -0.0021] | 0/4/6 | 0.031 |
| rad-dino | 16 | stack_rbf4 | 0.5616 | 0.5661 | -0.0045 [-0.0116, +0.0034] | 3/0/7 | 0.299 |

- stack_q1 vs stack_cl, test_f1: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0015
- stack_q025 vs stack_cl, test_f1: better at p<0.05 in 0 / 8 cells, worse in 1; mean delta -0.0009
- stack_rbf4 vs stack_cl, test_f1: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0005

### test_auc

| encoder | q | stack vs stack_cl | stack | stack_cl | delta [95% CI] | W/T/L | p |
|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | stack_q1 | 0.6689 | 0.6690 | -0.0001 [-0.0013, +0.0012] | 6/0/4 | 0.920 |
| medsiglip-448-v2 | 4 | stack_q025 | 0.6697 | 0.6690 | +0.0007 [-0.0003, +0.0020] | 6/0/4 | 0.309 |
| medsiglip-448-v2 | 4 | stack_rbf4 | 0.6668 | 0.6690 | -0.0022 [-0.0118, +0.0046] | 6/0/4 | 0.812 |
| medsiglip-448-v2 | 8 | stack_q1 | 0.7077 | 0.7068 | +0.0009 [-0.0004, +0.0020] | 8/0/2 | 0.207 |
| medsiglip-448-v2 | 8 | stack_q025 | 0.7071 | 0.7068 | +0.0002 [-0.0008, +0.0013] | 5/1/4 | 0.711 |
| medsiglip-448-v2 | 8 | stack_rbf4 | 0.7078 | 0.7068 | +0.0010 [-0.0023, +0.0044] | 6/0/4 | 0.611 |
| medsiglip-448-v2 | 11 | stack_q1 | 0.7438 | 0.7433 | +0.0005 [-0.0008, +0.0019] | 6/0/4 | 0.475 |
| medsiglip-448-v2 | 11 | stack_q025 | 0.7430 | 0.7433 | -0.0003 [-0.0012, +0.0004] | 6/1/3 | 0.570 |
| medsiglip-448-v2 | 11 | stack_rbf4 | 0.7430 | 0.7433 | -0.0003 [-0.0012, +0.0006] | 5/0/5 | 0.590 |
| medsiglip-448-v2 | 16 | stack_q1 | 0.7472 | 0.7474 | -0.0002 [-0.0011, +0.0007] | 3/0/7 | 0.619 |
| medsiglip-448-v2 | 16 | stack_q025 | 0.7476 | 0.7474 | +0.0002 [-0.0007, +0.0010] | 5/0/5 | 0.785 |
| medsiglip-448-v2 | 16 | stack_rbf4 | 0.7476 | 0.7474 | +0.0002 [-0.0002, +0.0006] | 7/0/3 | 0.488 |
| rad-dino | 4 | stack_q1 | 0.6968 | 0.6969 | -0.0002 [-0.0005, +0.0001] | 4/0/6 | 0.402 |
| rad-dino | 4 | stack_q025 | 0.6967 | 0.6969 | -0.0003 [-0.0010, +0.0005] | 3/2/5 | 0.531 |
| rad-dino | 4 | stack_rbf4 | 0.6958 | 0.6969 | -0.0011 [-0.0030, +0.0007] | 4/0/6 | 0.312 |
| rad-dino | 8 | stack_q1 | 0.7081 | 0.7086 | -0.0005 [-0.0015, +0.0005] | 4/0/6 | 0.404 |
| rad-dino | 8 | stack_q025 | 0.7084 | 0.7086 | -0.0002 [-0.0007, +0.0004] | 4/0/6 | 0.498 |
| rad-dino | 8 | stack_rbf4 | 0.7064 | 0.7086 | -0.0022 [-0.0051, +0.0006] | 3/0/7 | 0.201 |
| rad-dino | 11 | stack_q1 | 0.7156 | 0.7168 | -0.0012 [-0.0030, +0.0003] | 5/0/5 | 0.244 |
| rad-dino | 11 | stack_q025 | 0.7167 | 0.7168 | -0.0001 [-0.0007, +0.0005] | 4/1/5 | 0.758 |
| rad-dino | 11 | stack_rbf4 | 0.7153 | 0.7168 | -0.0015 [-0.0044, +0.0017] | 3/1/6 | 0.367 |
| rad-dino | 16 | stack_q1 | 0.7286 | 0.7295 | -0.0009 [-0.0023, +0.0006] | 4/0/6 | 0.285 |
| rad-dino | 16 | stack_q025 | 0.7299 | 0.7295 | +0.0003 [-0.0004, +0.0011] | 5/0/5 | 0.451 |
| rad-dino | 16 | stack_rbf4 | 0.7305 | 0.7295 | +0.0009 [-0.0018, +0.0035] | 6/0/4 | 0.514 |

- stack_q1 vs stack_cl, test_auc: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0002
- stack_q025 vs stack_cl, test_auc: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta +0.0001
- stack_rbf4 vs stack_cl, test_auc: better at p<0.05 in 0 / 8 cells, worse in 0; mean delta -0.0007

## Diversity: mean over seeds per cell (test split)

### pearson_scores

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.966 | 0.932 | 0.907 | 0.996 | 0.890 | 0.895 | 0.997 | 0.894 | 0.927 | 0.947 |
| medsiglip-448-v2 | 8 | 0.989 | 0.898 | 0.892 | 0.995 | 0.884 | 0.880 | 0.997 | 0.878 | 0.895 | 0.911 |
| medsiglip-448-v2 | 11 | 0.993 | 0.882 | 0.898 | 0.996 | 0.884 | 0.885 | 0.995 | 0.884 | 0.881 | 0.897 |
| medsiglip-448-v2 | 16 | 0.987 | 0.867 | 0.910 | 0.993 | 0.880 | 0.893 | 0.995 | 0.892 | 0.864 | 0.885 |
| rad-dino | 4 | 0.975 | 0.942 | 0.909 | 0.997 | 0.926 | 0.902 | 0.994 | 0.893 | 0.933 | 0.949 |
| rad-dino | 8 | 0.990 | 0.917 | 0.908 | 0.995 | 0.890 | 0.899 | 0.993 | 0.890 | 0.909 | 0.926 |
| rad-dino | 11 | 0.993 | 0.903 | 0.916 | 0.995 | 0.880 | 0.906 | 0.994 | 0.900 | 0.897 | 0.914 |
| rad-dino | 16 | 0.986 | 0.865 | 0.916 | 0.994 | 0.891 | 0.901 | 0.994 | 0.898 | 0.862 | 0.882 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.0899; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0056; cells p<0.05 with delta>0: 4, delta<0: 2 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0120; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.1001; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0044; cells p<0.05 with delta>0: 1, delta<0: 1 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.1366; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

### pearson_errors

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.879 | 0.880 | 0.822 | 0.957 | 0.749 | 0.803 | 0.953 | 0.803 | 0.866 | 0.909 |
| medsiglip-448-v2 | 8 | 0.940 | 0.788 | 0.775 | 0.944 | 0.730 | 0.761 | 0.948 | 0.743 | 0.772 | 0.808 |
| medsiglip-448-v2 | 11 | 0.937 | 0.744 | 0.753 | 0.944 | 0.702 | 0.740 | 0.929 | 0.739 | 0.742 | 0.756 |
| medsiglip-448-v2 | 16 | 0.910 | 0.718 | 0.777 | 0.934 | 0.598 | 0.751 | 0.924 | 0.729 | 0.694 | 0.748 |
| rad-dino | 4 | 0.919 | 0.905 | 0.853 | 0.953 | 0.813 | 0.857 | 0.932 | 0.841 | 0.878 | 0.909 |
| rad-dino | 8 | 0.932 | 0.821 | 0.787 | 0.936 | 0.758 | 0.790 | 0.926 | 0.783 | 0.823 | 0.828 |
| rad-dino | 11 | 0.941 | 0.803 | 0.792 | 0.951 | 0.713 | 0.789 | 0.935 | 0.802 | 0.809 | 0.810 |
| rad-dino | 16 | 0.911 | 0.729 | 0.742 | 0.920 | 0.709 | 0.750 | 0.925 | 0.733 | 0.714 | 0.734 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.1410; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0185; cells p<0.05 with delta>0: 4, delta<0: 1 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0075; cells p<0.05 with delta>0: 1, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.1621; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0586; cells p<0.05 with delta>0: 0, delta<0: 4 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.1585; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

### kappa

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.884 | 0.886 | 0.829 | 0.959 | 0.757 | 0.812 | 0.955 | 0.813 | 0.873 | 0.913 |
| medsiglip-448-v2 | 8 | 0.945 | 0.804 | 0.793 | 0.948 | 0.749 | 0.780 | 0.952 | 0.763 | 0.789 | 0.822 |
| medsiglip-448-v2 | 11 | 0.943 | 0.769 | 0.778 | 0.950 | 0.726 | 0.767 | 0.937 | 0.764 | 0.766 | 0.779 |
| medsiglip-448-v2 | 16 | 0.919 | 0.746 | 0.801 | 0.941 | 0.627 | 0.777 | 0.933 | 0.758 | 0.725 | 0.774 |
| rad-dino | 4 | 0.924 | 0.911 | 0.863 | 0.955 | 0.826 | 0.867 | 0.937 | 0.852 | 0.886 | 0.914 |
| rad-dino | 8 | 0.937 | 0.835 | 0.804 | 0.940 | 0.776 | 0.806 | 0.931 | 0.799 | 0.837 | 0.842 |
| rad-dino | 11 | 0.946 | 0.818 | 0.807 | 0.954 | 0.735 | 0.805 | 0.940 | 0.817 | 0.824 | 0.824 |
| rad-dino | 16 | 0.920 | 0.755 | 0.766 | 0.928 | 0.735 | 0.773 | 0.932 | 0.756 | 0.740 | 0.759 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.1290; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0172; cells p<0.05 with delta>0: 4, delta<0: 1 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0068; cells p<0.05 with delta>0: 1, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.1487; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0570; cells p<0.05 with delta>0: 0, delta<0: 4 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.1511; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

### disagreement

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.055 | 0.055 | 0.082 | 0.020 | 0.116 | 0.091 | 0.022 | 0.091 | 0.062 | 0.042 |
| medsiglip-448-v2 | 8 | 0.027 | 0.096 | 0.101 | 0.025 | 0.122 | 0.108 | 0.024 | 0.116 | 0.103 | 0.087 |
| medsiglip-448-v2 | 11 | 0.028 | 0.112 | 0.108 | 0.024 | 0.130 | 0.113 | 0.030 | 0.114 | 0.113 | 0.107 |
| medsiglip-448-v2 | 16 | 0.039 | 0.122 | 0.097 | 0.028 | 0.174 | 0.108 | 0.032 | 0.118 | 0.133 | 0.109 |
| rad-dino | 4 | 0.037 | 0.043 | 0.067 | 0.022 | 0.085 | 0.065 | 0.031 | 0.072 | 0.056 | 0.042 |
| rad-dino | 8 | 0.031 | 0.080 | 0.095 | 0.029 | 0.108 | 0.094 | 0.033 | 0.098 | 0.080 | 0.077 |
| rad-dino | 11 | 0.027 | 0.089 | 0.094 | 0.022 | 0.128 | 0.096 | 0.029 | 0.090 | 0.087 | 0.086 |
| rad-dino | 16 | 0.040 | 0.120 | 0.115 | 0.035 | 0.128 | 0.112 | 0.033 | 0.120 | 0.128 | 0.119 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells -0.0630; cells p<0.05 with delta>0: 0, delta<0: 8 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells -0.0085; cells p<0.05 with delta>0: 1, delta<0: 4 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells -0.0034; cells p<0.05 with delta>0: 0, delta<0: 1 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells -0.0726; cells p<0.05 with delta>0: 0, delta<0: 8 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells +0.0255; cells p<0.05 with delta>0: 3, delta<0: 0 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells +0.0698; cells p<0.05 with delta>0: 8, delta<0: 0 of 8

### double_fault

| encoder | q | qsvm_b1 vs svm_rbf | qsvm_b1 vs svm_linear | qsvm_b025 vs svm_rbf | qsvm_b025 vs svm_linear | svm_rbf vs svm_rbf4 | svm_linear vs svm_rbf | svm_linear vs logreg | svm_rbf vs logreg | qsvm_b1 vs logreg | qsvm_b1 vs qsvm_b025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.325 | 0.328 | 0.313 | 0.347 | 0.305 | 0.311 | 0.352 | 0.315 | 0.329 | 0.333 |
| medsiglip-448-v2 | 8 | 0.336 | 0.300 | 0.294 | 0.331 | 0.284 | 0.293 | 0.335 | 0.290 | 0.298 | 0.303 |
| medsiglip-448-v2 | 11 | 0.315 | 0.263 | 0.263 | 0.295 | 0.255 | 0.260 | 0.292 | 0.260 | 0.263 | 0.265 |
| medsiglip-448-v2 | 16 | 0.303 | 0.255 | 0.268 | 0.295 | 0.226 | 0.263 | 0.294 | 0.258 | 0.249 | 0.260 |
| rad-dino | 4 | 0.327 | 0.327 | 0.311 | 0.337 | 0.305 | 0.314 | 0.333 | 0.309 | 0.319 | 0.326 |
| rad-dino | 8 | 0.324 | 0.298 | 0.289 | 0.320 | 0.283 | 0.291 | 0.322 | 0.291 | 0.300 | 0.298 |
| rad-dino | 11 | 0.326 | 0.298 | 0.291 | 0.330 | 0.272 | 0.294 | 0.329 | 0.296 | 0.298 | 0.296 |
| rad-dino | 16 | 0.310 | 0.269 | 0.276 | 0.315 | 0.261 | 0.275 | 0.316 | 0.273 | 0.267 | 0.272 |

- qsvm_b1|svm_rbf minus rbf|linear: mean delta over cells +0.0330; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- qsvm_b1|svm_linear minus rbf|linear: mean delta over cells +0.0045; cells p<0.05 with delta>0: 3, delta<0: 1 of 8
- qsvm_b025|svm_rbf minus rbf|linear: mean delta over cells +0.0006; cells p<0.05 with delta>0: 1, delta<0: 0 of 8
- qsvm_b025|svm_linear minus rbf|linear: mean delta over cells +0.0339; cells p<0.05 with delta>0: 8, delta<0: 0 of 8
- svm_rbf4|svm_rbf minus rbf|linear: mean delta over cells -0.0138; cells p<0.05 with delta>0: 0, delta<0: 2 of 8
- svm_rbf4|svm_linear minus rbf|linear: mean delta over cells -0.0373; cells p<0.05 with delta>0: 0, delta<0: 8 of 8

