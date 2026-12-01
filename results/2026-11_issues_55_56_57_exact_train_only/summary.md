# Summary tables (written by i55_57_to_aggregate.py; train-only MinMax, aggregates only)

Paired cells read: mean difference [95 percent bootstrap interval] verdict. Verdict: ahead or behind = Holm-adjusted two-sided sign-flip p below 0.05 over the 8 cells of the contrast (the two 'all q' cells are adjusted as their own family); tie = not ahead or behind and the interval inside plus or minus 0.02 F1; not separated = otherwise.

## Validity

| check | value | expected | passed |
|---|---|---|---|
| units present, issue 55 | 80 | 80 | True |
| all metrics finite, issue 55 | 1 | 1 | True |
| runs with no positive prediction or F1 = 0, issue 55 | 0 |  |  |
| units present, issue 56 | 80 | 80 | True |
| all metrics finite, issue 56 | 1 | 1 | True |
| runs with no positive prediction or F1 = 0, issue 56 | 0 |  |  |
| units present, issue 57 | 80 | 80 | True |
| all metrics finite, issue 57 | 1 | 1 | True |
| runs with no positive prediction or F1 = 0, issue 57 | 0 |  |  |
| i55 q beta 1 vs rerun_v2 qsvm_bal: largest absolute F1 difference of a cell mean | 0 | <= 0.005 | True |
| i55 q beta 1 vs rerun_v2 qsvm_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i55 q beta 0.25 vs rerun_v2 qsvm_bal_b0.25: largest absolute F1 difference of a cell mean | 0.000795 | <= 0.005 | True |
| i55 q beta 0.25 vs rerun_v2 qsvm_bal_b0.25: runs compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0080 |  |  |
| i55 rbf vs rerun_v2 svm_rbf_bal: largest absolute F1 difference of a cell mean | 0.000348 | <= 0.005 | True |
| i55 rbf vs rerun_v2 svm_rbf_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0035 |  |  |
| i55 lin (precomputed) vs rerun_v2 svm_linear_bal: largest absolute F1 difference of a cell mean | 0.000604 | <= 0.005 | True |
| i55 lin (precomputed) vs rerun_v2 svm_linear_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 5 / 0.0034 |  |  |
| i55 svm_linear_bal vs rerun_v2 svm_linear_bal: largest absolute F1 difference of a cell mean | 0.000604 | <= 0.005 | True |
| i55 svm_linear_bal vs rerun_v2 svm_linear_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 5 / 0.0034 |  |  |
| i55 svm_rbf_cv vs rerun_v2 svm_rbf_cv: largest absolute F1 difference of a cell mean | 0.00171 | <= 0.005 | True |
| i55 svm_rbf_cv vs rerun_v2 svm_rbf_cv: runs compared / differing by more than 1e-9 / largest run difference | 80 / 5 / 0.0138 |  |  |
| i56 pca q vs rerun_v2 qsvm_bal: largest absolute F1 difference of a cell mean | 0 | <= 0.005 | True |
| i56 pca q vs rerun_v2 qsvm_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i56 pca rbf vs rerun_v2 svm_rbf_bal: largest absolute F1 difference of a cell mean | 0.000348 | <= 0.005 | True |
| i56 pca rbf vs rerun_v2 svm_rbf_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0035 |  |  |
| i56 pca svm_rbf_cv vs rerun_v2 svm_rbf_cv: largest absolute F1 difference of a cell mean | 0.00171 | <= 0.005 | True |
| i56 pca svm_rbf_cv vs rerun_v2 svm_rbf_cv: runs compared / differing by more than 1e-9 / largest run difference | 80 / 4 / 0.0138 |  |  |
| i57 q_b1 vs rerun_v2 qsvm_bal: largest absolute F1 difference of a cell mean | 0 | <= 0.005 | True |
| i57 q_b1 vs rerun_v2 qsvm_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i57 rbf vs rerun_v2 svm_rbf_bal: largest absolute F1 difference of a cell mean | 0.000348 | <= 0.005 | True |
| i57 rbf vs rerun_v2 svm_rbf_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0035 |  |  |
| i57 svm_rbf_cv vs rerun_v2 svm_rbf_cv: largest absolute F1 difference of a cell mean | 0.00171 | <= 0.005 | True |
| i57 svm_rbf_cv vs rerun_v2 svm_rbf_cv: runs compared / differing by more than 1e-9 / largest run difference | 80 / 4 / 0.0138 |  |  |
| quantum SVM at beta 1 computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0 | <= 0.005 | True |
| quantum SVM at beta 1 computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| balanced RBF computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0 | <= 0.005 | True |
| balanced RBF computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| linear kernel computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000353 | <= 0.005 | True |
| linear kernel computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 4 / 0.0034 |  |  |
| svm_linear_bal (bar) computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000353 | <= 0.005 | True |
| svm_linear_bal (bar) computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 4 / 0.0034 |  |  |
| svm_rbf_cv (bar) computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000335 | <= 0.005 | True |
| svm_rbf_cv (bar) computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 1 / 0.0034 |  |  |
| rule as first written, replaced by amendment 2: the bar identical across the issues, largest absolute F1 difference of a run | 0.00341 | <= 1e-9 | False |
| issue 57: largest absolute difference of the MPS and the statevector training Gram at the selected bandwidths | 1e-08 | <= 1e-7 | True |

## Issue 55: outcome by the rule of the runbook

- **beta 1: outcome O2, non-zero weight without a gain: the quantum kernel is used as a substitute, not as extra information.** Learned weight on K_Q: mean 0.16 over 80 runs (cell means 0.03 to 0.30; exactly 0 in 39 runs, 0.5 or more in 7); weights within 0.005 CV-F1 of the best span a quantum weight of 0.01 to 0.55 on average. Combined kernel minus the classical-only combination: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0041 to +0.0043 F1. Combined kernel minus the balanced RBF: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0054 to +0.0071 F1. Combined kernel minus the CV-tuned RBF: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0075 to +0.0077 F1. Combined kernel minus the quantum kernel alone: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0014 to +0.0127 F1. Combined kernel minus the linear kernel alone: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0067 to +0.0182 F1. Same rule on AUC: combined minus classical-only: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0036 to +0.0020 AUC; combined minus balanced RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0015 to +0.0137 AUC.
- **beta 0.25: outcome O2, non-zero weight without a gain: the quantum kernel is used as a substitute, not as extra information.** Learned weight on K_Q: mean 0.40 over 80 runs (cell means 0.20 to 0.62; exactly 0 in 12 runs, 0.5 or more in 29); weights within 0.005 CV-F1 of the best span a quantum weight of 0.03 to 0.83 on average. Combined kernel minus the classical-only combination: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0039 to +0.0035 F1. Combined kernel minus the balanced RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0051 to +0.0119 F1. Combined kernel minus the CV-tuned RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0120 to +0.0041 F1. Combined kernel minus the quantum kernel alone: ahead in 1, behind in 0, tie in 4, not separated in 3 of 8 cells; cell means -0.0118 to +0.0155 F1 (ahead: rad-dino q16). Combined kernel minus the linear kernel alone: ahead in 1, behind in 0, tie in 4, not separated in 3 of 8 cells; cell means -0.0095 to +0.0150 F1 (ahead: rad-dino q16). Same rule on AUC: combined minus classical-only: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0030 to +0.0018 AUC; combined minus balanced RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0028 to +0.0133 AUC.

## Issue 55: learned weights (means over seeds)

| encoder | beta | q | n | a_mean | a_sd | b_mean | c_mean | n_a_zero | n_a_ge_half | share_q | share_rbf | share_lin | a_min_flat | a_max_flat | cv_gain_of_q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 1 | 4 | 10 | 0.17 | 0.25 | 0.08 | 0.75 | 5 | 2 | 0.20 | 0.08 | 0.72 | 0.02 | 0.74 | 0.0011 |
| medsiglip-448-v2 | 1 | 8 | 10 | 0.14 | 0.15 | 0.12 | 0.74 | 4 | 0 | 0.14 | 0.12 | 0.74 | 0.01 | 0.56 | 0.0018 |
| medsiglip-448-v2 | 1 | 11 | 10 | 0.23 | 0.32 | 0.18 | 0.59 | 5 | 2 | 0.21 | 0.16 | 0.63 | 0.03 | 0.48 | 0.0015 |
| medsiglip-448-v2 | 1 | 16 | 10 | 0.03 | 0.05 | 0.16 | 0.81 | 7 | 0 | 0.02 | 0.11 | 0.87 | 0.00 | 0.17 | 0.0005 |
| medsiglip-448-v2 | 0.25 | 4 | 10 | 0.62 | 0.38 | 0.14 | 0.24 | 0 | 6 | 0.65 | 0.14 | 0.20 | 0.03 | 0.87 | 0.0032 |
| medsiglip-448-v2 | 0.25 | 8 | 10 | 0.62 | 0.32 | 0.13 | 0.25 | 1 | 7 | 0.62 | 0.13 | 0.25 | 0.10 | 0.90 | 0.0022 |
| medsiglip-448-v2 | 0.25 | 11 | 10 | 0.20 | 0.20 | 0.30 | 0.50 | 3 | 1 | 0.18 | 0.28 | 0.54 | 0.00 | 0.78 | 0.0014 |
| medsiglip-448-v2 | 0.25 | 16 | 10 | 0.21 | 0.21 | 0.23 | 0.56 | 3 | 1 | 0.17 | 0.19 | 0.64 | 0.00 | 0.73 | 0.0012 |
| rad-dino | 1 | 4 | 10 | 0.20 | 0.29 | 0.24 | 0.56 | 4 | 1 | 0.22 | 0.29 | 0.49 | 0.00 | 0.78 | 0.0014 |
| rad-dino | 1 | 8 | 10 | 0.30 | 0.27 | 0.15 | 0.55 | 2 | 2 | 0.29 | 0.15 | 0.56 | 0.01 | 0.76 | 0.0021 |
| rad-dino | 1 | 11 | 10 | 0.09 | 0.14 | 0.27 | 0.64 | 6 | 0 | 0.08 | 0.25 | 0.67 | 0.00 | 0.50 | 0.0009 |
| rad-dino | 1 | 16 | 10 | 0.10 | 0.14 | 0.19 | 0.71 | 6 | 0 | 0.06 | 0.15 | 0.79 | 0.00 | 0.37 | 0.0011 |
| rad-dino | 0.25 | 4 | 10 | 0.34 | 0.34 | 0.32 | 0.34 | 2 | 3 | 0.36 | 0.35 | 0.29 | 0.00 | 0.88 | 0.0011 |
| rad-dino | 0.25 | 8 | 10 | 0.37 | 0.24 | 0.39 | 0.24 | 1 | 2 | 0.38 | 0.38 | 0.24 | 0.05 | 0.79 | 0.0019 |
| rad-dino | 0.25 | 11 | 10 | 0.39 | 0.29 | 0.29 | 0.32 | 1 | 4 | 0.38 | 0.28 | 0.35 | 0.05 | 0.85 | 0.0018 |
| rad-dino | 0.25 | 16 | 10 | 0.44 | 0.31 | 0.22 | 0.34 | 1 | 5 | 0.38 | 0.19 | 0.42 | 0.00 | 0.81 | 0.0021 |

## Issue 55: learned weights per seed (a/b/c in tenths: quantum/RBF/linear)

| encoder | beta | q | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 1 | 4 | 7/3/0 | 5/5/0 | 0/0/10 | 0/0/10 | 1/0/9 | 3/0/7 | 0/0/10 | 1/0/9 | 0/0/10 | 0/0/10 |
| medsiglip-448-v2 | 1 | 8 | 0/0/10 | 1/2/7 | 3/0/7 | 2/1/7 | 1/5/4 | 0/4/6 | 3/0/7 | 4/0/6 | 0/0/10 | 0/0/10 |
| medsiglip-448-v2 | 1 | 11 | 2/2/6 | 0/9/1 | 10/0/0 | 3/0/7 | 0/0/10 | 5/2/3 | 0/0/10 | 3/0/7 | 0/3/7 | 0/2/8 |
| medsiglip-448-v2 | 1 | 16 | 0/1/9 | 1/2/7 | 1/4/5 | 0/0/10 | 0/0/10 | 0/1/9 | 1/2/7 | 0/0/10 | 0/5/5 | 0/1/9 |
| medsiglip-448-v2 | 0.25 | 4 | 10/0/0 | 4/6/0 | 9/0/1 | 10/0/0 | 7/0/3 | 2/7/1 | 9/0/1 | 9/1/0 | 1/0/9 | 1/0/9 |
| medsiglip-448-v2 | 0.25 | 8 | 5/0/5 | 10/0/0 | 4/4/2 | 10/0/0 | 4/4/2 | 0/4/6 | 8/1/1 | 7/0/3 | 9/0/1 | 5/0/5 |
| medsiglip-448-v2 | 0.25 | 11 | 4/1/5 | 0/9/1 | 0/6/4 | 6/3/1 | 3/0/7 | 3/6/1 | 2/0/8 | 1/2/7 | 0/3/7 | 1/0/9 |
| medsiglip-448-v2 | 0.25 | 16 | 1/1/8 | 4/6/0 | 1/5/4 | 3/0/7 | 4/0/6 | 0/1/9 | 6/4/0 | 0/0/10 | 0/5/5 | 2/1/7 |
| rad-dino | 1 | 4 | 9/1/0 | 1/0/9 | 0/8/2 | 1/6/3 | 0/7/3 | 0/1/9 | 1/1/8 | 4/0/6 | 0/0/10 | 4/0/6 |
| rad-dino | 1 | 8 | 1/1/8 | 1/0/9 | 0/4/6 | 7/3/0 | 8/2/0 | 3/0/7 | 3/5/2 | 3/0/7 | 0/0/10 | 4/0/6 |
| rad-dino | 1 | 11 | 0/3/7 | 0/1/9 | 2/8/0 | 4/0/6 | 2/0/8 | 0/1/9 | 0/2/8 | 1/9/0 | 0/0/10 | 0/3/7 |
| rad-dino | 1 | 16 | 0/2/8 | 0/0/10 | 3/1/6 | 0/0/10 | 1/1/8 | 0/9/1 | 0/6/4 | 3/0/7 | 0/0/10 | 3/0/7 |
| rad-dino | 0.25 | 4 | 8/1/1 | 9/0/1 | 1/9/0 | 2/6/2 | 0/7/3 | 7/1/2 | 4/5/1 | 1/1/8 | 0/0/10 | 2/2/6 |
| rad-dino | 0.25 | 8 | 4/1/5 | 5/0/5 | 4/4/2 | 1/9/0 | 4/6/0 | 4/2/4 | 3/3/4 | 3/7/0 | 9/0/1 | 0/7/3 |
| rad-dino | 0.25 | 11 | 2/3/5 | 8/1/1 | 1/9/0 | 6/4/0 | 4/3/3 | 7/1/2 | 2/2/6 | 7/3/0 | 0/0/10 | 2/3/5 |
| rad-dino | 0.25 | 16 | 3/2/5 | 1/0/9 | 3/5/2 | 8/0/2 | 6/1/3 | 2/7/1 | 9/1/0 | 7/2/1 | 0/0/10 | 5/4/1 |

## Issue 55: mean test F1 and kernel geometry

| encoder | beta | q | quantum | rbf | lin | mkl2 | mkl3 | svm_linear_bal | svm_rbf_cv | g_rbf_to_q | g_rbf_to_mkl3 | s_q | s_rbf | s_lin | s_mkl3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 1 | 4 | 0.5063 | 0.4978 | 0.5116 | 0.5007 | 0.5049 | 0.5116 | 0.5009 | 1.356 | 1.841 | 1.3 | 2.0 | 0.5 | 1.1 |
| medsiglip-448-v2 | 1 | 8 | 0.5223 | 0.5272 | 0.5258 | 0.5308 | 0.5267 | 0.5258 | 0.5305 | 1.175 | 1.615 | 2.7 | 3.3 | 1.3 | 2.1 |
| medsiglip-448-v2 | 1 | 11 | 0.5488 | 0.5529 | 0.5605 | 0.5619 | 0.5596 | 0.5605 | 0.5613 | 1.104 | 1.456 | 4.1 | 4.3 | 1.9 | 3.1 |
| medsiglip-448-v2 | 1 | 16 | 0.5465 | 0.5552 | 0.5631 | 0.5586 | 0.5592 | 0.5631 | 0.5666 | 0.973 | 1.528 | 6.0 | 5.0 | 2.4 | 3.2 |
| medsiglip-448-v2 | 0.25 | 4 | 0.5078 | 0.4978 | 0.5116 | 0.5007 | 0.5021 | 0.5116 | 0.5009 | 2.339 | 2.043 | 1.8 | 2.0 | 0.5 | 1.5 |
| medsiglip-448-v2 | 0.25 | 8 | 0.5223 | 0.5272 | 0.5258 | 0.5308 | 0.5274 | 0.5258 | 0.5305 | 2.541 | 2.061 | 2.7 | 3.3 | 1.3 | 2.2 |
| medsiglip-448-v2 | 0.25 | 11 | 0.5587 | 0.5529 | 0.5605 | 0.5619 | 0.5648 | 0.5605 | 0.5613 | 2.548 | 1.549 | 3.4 | 4.3 | 1.9 | 2.8 |
| medsiglip-448-v2 | 0.25 | 16 | 0.5665 | 0.5552 | 0.5631 | 0.5586 | 0.5547 | 0.5631 | 0.5666 | 2.508 | 1.585 | 3.6 | 5.0 | 2.4 | 3.2 |
| rad-dino | 1 | 4 | 0.5221 | 0.5330 | 0.5131 | 0.5255 | 0.5276 | 0.5131 | 0.5259 | 1.412 | 1.573 | 1.4 | 2.0 | 0.7 | 1.5 |
| rad-dino | 1 | 8 | 0.5390 | 0.5362 | 0.5238 | 0.5354 | 0.5394 | 0.5238 | 0.5317 | 1.206 | 1.512 | 2.5 | 3.0 | 1.2 | 2.2 |
| rad-dino | 1 | 11 | 0.5447 | 0.5430 | 0.5267 | 0.5451 | 0.5449 | 0.5267 | 0.5436 | 1.155 | 1.509 | 3.5 | 3.7 | 1.6 | 2.6 |
| rad-dino | 1 | 16 | 0.5565 | 0.5581 | 0.5493 | 0.5598 | 0.5641 | 0.5493 | 0.5592 | 1.095 | 1.521 | 5.0 | 4.2 | 2.1 | 2.7 |
| rad-dino | 0.25 | 4 | 0.5147 | 0.5330 | 0.5131 | 0.5255 | 0.5280 | 0.5131 | 0.5259 | 2.287 | 1.741 | 2.2 | 2.0 | 0.7 | 1.7 |
| rad-dino | 0.25 | 8 | 0.5287 | 0.5362 | 0.5238 | 0.5354 | 0.5320 | 0.5238 | 0.5317 | 2.386 | 1.709 | 2.6 | 3.0 | 1.2 | 2.2 |
| rad-dino | 0.25 | 11 | 0.5342 | 0.5430 | 0.5267 | 0.5451 | 0.5417 | 0.5267 | 0.5436 | 2.433 | 1.743 | 2.8 | 3.7 | 1.6 | 2.5 |
| rad-dino | 0.25 | 16 | 0.5478 | 0.5581 | 0.5493 | 0.5598 | 0.5633 | 0.5493 | 0.5592 | 2.261 | 1.705 | 3.0 | 4.2 | 2.1 | 2.9 |

## Issue 55: paired comparison (test F1)

| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |
|---|---|---|---|---|---|---|---|
| mkl3 minus mkl2 (classical only) | beta 1 | medsiglip-448-v2 | +0.0041 [-0.0021, +0.0108] tie | -0.0041 [-0.0075, -0.0010] tie | -0.0023 [-0.0098, +0.0020] tie | +0.0006 [-0.0021, +0.0045] tie | -0.0004 [-0.0021, +0.0014] tie |
| mkl3 minus mkl2 (classical only) | beta 1 | rad-dino | +0.0020 [-0.0022, +0.0074] tie | +0.0040 [-0.0044, +0.0157] tie | -0.0002 [-0.0043, +0.0030] tie | +0.0043 [-0.0017, +0.0121] tie | +0.0025 [-0.0010, +0.0073] tie |
| mkl3 minus rbf | beta 1 | medsiglip-448-v2 | +0.0071 [-0.0046, +0.0183] tie | -0.0005 [-0.0078, +0.0072] tie | +0.0067 [-0.0037, +0.0175] tie | +0.0040 [-0.0125, +0.0195] tie | +0.0043 [-0.0032, +0.0114] tie |
| mkl3 minus rbf | beta 1 | rad-dino | -0.0054 [-0.0124, +0.0015] tie | +0.0032 [-0.0084, +0.0158] tie | +0.0019 [-0.0118, +0.0178] tie | +0.0060 [-0.0057, +0.0191] tie | +0.0014 [-0.0035, +0.0070] tie |
| mkl3 minus q | beta 1 | medsiglip-448-v2 | -0.0014 [-0.0102, +0.0073] tie | +0.0044 [-0.0071, +0.0155] tie | +0.0108 [+0.0023, +0.0184] tie | +0.0127 [-0.0057, +0.0325] not separated | +0.0066 [-0.0025, +0.0154] tie |
| mkl3 minus q | beta 1 | rad-dino | +0.0055 [-0.0021, +0.0131] tie | +0.0004 [-0.0089, +0.0087] tie | +0.0002 [-0.0142, +0.0136] tie | +0.0076 [-0.0047, +0.0190] tie | +0.0034 [-0.0044, +0.0099] tie |
| mkl3 minus lin | beta 1 | medsiglip-448-v2 | -0.0067 [-0.0191, +0.0046] tie | +0.0009 [-0.0077, +0.0101] tie | -0.0009 [-0.0119, +0.0091] tie | -0.0040 [-0.0150, +0.0074] tie | -0.0027 [-0.0085, +0.0022] tie |
| mkl3 minus lin | beta 1 | rad-dino | +0.0145 [+0.0049, +0.0247] not separated | +0.0156 [+0.0008, +0.0306] not separated | +0.0182 [+0.0043, +0.0337] not separated | +0.0148 [+0.0002, +0.0321] not separated | +0.0158 [+0.0067, +0.0251] ahead |
| mkl3 minus svm_rbf_cv (bar) | beta 1 | medsiglip-448-v2 | +0.0039 [-0.0038, +0.0119] tie | -0.0038 [-0.0141, +0.0094] tie | -0.0017 [-0.0089, +0.0049] tie | -0.0075 [-0.0178, +0.0027] tie | -0.0022 [-0.0062, +0.0032] tie |
| mkl3 minus svm_rbf_cv (bar) | beta 1 | rad-dino | +0.0017 [-0.0056, +0.0088] tie | +0.0077 [+0.0005, +0.0162] tie | +0.0013 [-0.0101, +0.0123] tie | +0.0048 [-0.0047, +0.0140] tie | +0.0039 [-0.0006, +0.0083] tie |
| mkl3 minus svm_linear_bal (bar) | beta 1 | medsiglip-448-v2 | -0.0067 [-0.0191, +0.0046] tie | +0.0009 [-0.0077, +0.0101] tie | -0.0009 [-0.0119, +0.0091] tie | -0.0040 [-0.0150, +0.0074] tie | -0.0027 [-0.0085, +0.0022] tie |
| mkl3 minus svm_linear_bal (bar) | beta 1 | rad-dino | +0.0145 [+0.0049, +0.0247] not separated | +0.0156 [+0.0008, +0.0306] not separated | +0.0182 [+0.0043, +0.0337] not separated | +0.0148 [+0.0002, +0.0321] not separated | +0.0158 [+0.0067, +0.0251] ahead |
| q minus rbf | beta 1 | medsiglip-448-v2 | +0.0085 [-0.0024, +0.0220] not separated | -0.0049 [-0.0134, +0.0031] tie | -0.0041 [-0.0154, +0.0066] tie | -0.0087 [-0.0186, +0.0001] tie | -0.0023 [-0.0063, +0.0016] tie |
| q minus rbf | beta 1 | rad-dino | -0.0110 [-0.0187, -0.0021] tie | +0.0028 [-0.0056, +0.0116] tie | +0.0017 [-0.0078, +0.0104] tie | -0.0016 [-0.0162, +0.0147] tie | -0.0020 [-0.0080, +0.0044] tie |
| mkl2 minus rbf | beta 1 | medsiglip-448-v2 | +0.0029 [-0.0093, +0.0154] tie | +0.0036 [-0.0025, +0.0093] tie | +0.0090 [-0.0043, +0.0246] not separated | +0.0034 [-0.0118, +0.0166] tie | +0.0047 [-0.0023, +0.0114] tie |
| mkl2 minus rbf | beta 1 | rad-dino | -0.0075 [-0.0159, +0.0006] tie | -0.0008 [-0.0094, +0.0074] tie | +0.0021 [-0.0124, +0.0187] tie | +0.0017 [-0.0146, +0.0181] tie | -0.0011 [-0.0079, +0.0060] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 1 | medsiglip-448-v2 | +0.0054 [-0.0026, +0.0137] tie | -0.0082 [-0.0194, +0.0036] tie | -0.0125 [-0.0253, +0.0005] not separated | -0.0202 [-0.0358, -0.0063] not separated | -0.0089 [-0.0180, +0.0001] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 1 | rad-dino | -0.0038 [-0.0131, +0.0048] tie | +0.0074 [-0.0031, +0.0174] tie | +0.0011 [-0.0152, +0.0209] not separated | -0.0028 [-0.0159, +0.0124] tie | +0.0005 [-0.0079, +0.0106] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 1 | medsiglip-448-v2 | -0.0053 [-0.0174, +0.0068] tie | -0.0035 [-0.0181, +0.0104] tie | -0.0118 [-0.0280, +0.0044] not separated | -0.0167 [-0.0351, +0.0017] not separated | -0.0093 [-0.0179, -0.0003] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 1 | rad-dino | +0.0090 [-0.0003, +0.0220] not separated | +0.0152 [+0.0003, +0.0279] not separated | +0.0180 [-0.0048, +0.0424] not separated | +0.0072 [-0.0151, +0.0346] not separated | +0.0123 [-0.0018, +0.0280] not separated |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 1 | medsiglip-448-v2 | -0.0002 [-0.0079, +0.0088] tie | +0.0003 [-0.0095, +0.0126] tie | +0.0006 [-0.0051, +0.0062] tie | -0.0081 [-0.0183, +0.0026] tie | -0.0018 [-0.0052, +0.0023] tie |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 1 | rad-dino | -0.0004 [-0.0076, +0.0074] tie | +0.0037 [-0.0116, +0.0165] tie | +0.0015 [-0.0080, +0.0112] tie | +0.0005 [-0.0080, +0.0094] tie | +0.0013 [-0.0044, +0.0065] tie |
| mkl2 minus lin (post hoc) | beta 1 | medsiglip-448-v2 | -0.0108 [-0.0206, -0.0024] not separated | +0.0050 [-0.0055, +0.0166] tie | +0.0014 [-0.0060, +0.0087] tie | -0.0046 [-0.0139, +0.0056] tie | -0.0023 [-0.0072, +0.0018] tie |
| mkl2 minus lin (post hoc) | beta 1 | rad-dino | +0.0125 [+0.0046, +0.0210] not separated | +0.0116 [-0.0041, +0.0240] not separated | +0.0184 [+0.0065, +0.0319] not separated | +0.0105 [-0.0037, +0.0289] not separated | +0.0132 [+0.0055, +0.0216] ahead |
| mkl3 minus mkl2 (classical only) | beta 0.25 | medsiglip-448-v2 | +0.0013 [-0.0072, +0.0094] tie | -0.0034 [-0.0087, +0.0012] tie | +0.0029 [-0.0011, +0.0073] tie | -0.0039 [-0.0086, +0.0000] tie | -0.0008 [-0.0042, +0.0028] tie |
| mkl3 minus mkl2 (classical only) | beta 0.25 | rad-dino | +0.0024 [-0.0022, +0.0068] tie | -0.0034 [-0.0126, +0.0045] tie | -0.0033 [-0.0081, +0.0011] tie | +0.0035 [-0.0056, +0.0119] tie | -0.0002 [-0.0032, +0.0026] tie |
| mkl3 minus rbf | beta 0.25 | medsiglip-448-v2 | +0.0043 [-0.0089, +0.0171] tie | +0.0002 [-0.0086, +0.0089] tie | +0.0119 [+0.0013, +0.0244] not separated | -0.0005 [-0.0151, +0.0129] tie | +0.0040 [-0.0037, +0.0110] tie |
| mkl3 minus rbf | beta 0.25 | rad-dino | -0.0051 [-0.0118, +0.0013] tie | -0.0043 [-0.0165, +0.0058] tie | -0.0013 [-0.0148, +0.0154] tie | +0.0052 [-0.0120, +0.0220] not separated | -0.0013 [-0.0092, +0.0067] tie |
| mkl3 minus q | beta 0.25 | medsiglip-448-v2 | -0.0057 [-0.0156, +0.0028] tie | +0.0051 [-0.0025, +0.0141] tie | +0.0061 [-0.0017, +0.0148] tie | -0.0118 [-0.0215, -0.0018] not separated | -0.0016 [-0.0083, +0.0050] tie |
| mkl3 minus q | beta 0.25 | rad-dino | +0.0132 [+0.0014, +0.0253] not separated | +0.0033 [-0.0071, +0.0148] tie | +0.0075 [-0.0077, +0.0225] not separated | +0.0155 [+0.0070, +0.0264] ahead | +0.0099 [+0.0017, +0.0175] tie |
| mkl3 minus lin | beta 0.25 | medsiglip-448-v2 | -0.0095 [-0.0189, -0.0003] tie | +0.0016 [-0.0096, +0.0147] tie | +0.0043 [-0.0028, +0.0114] tie | -0.0085 [-0.0203, +0.0038] not separated | -0.0030 [-0.0094, +0.0025] tie |
| mkl3 minus lin | beta 0.25 | rad-dino | +0.0149 [+0.0064, +0.0239] not separated | +0.0081 [-0.0032, +0.0182] tie | +0.0150 [+0.0014, +0.0296] not separated | +0.0140 [+0.0043, +0.0282] ahead | +0.0130 [+0.0059, +0.0207] ahead |
| mkl3 minus svm_rbf_cv (bar) | beta 0.25 | medsiglip-448-v2 | +0.0011 [-0.0074, +0.0096] tie | -0.0031 [-0.0149, +0.0110] tie | +0.0035 [-0.0003, +0.0068] tie | -0.0120 [-0.0208, -0.0025] not separated | -0.0026 [-0.0079, +0.0039] tie |
| mkl3 minus svm_rbf_cv (bar) | beta 0.25 | rad-dino | +0.0021 [-0.0041, +0.0075] tie | +0.0003 [-0.0135, +0.0135] tie | -0.0019 [-0.0136, +0.0109] tie | +0.0041 [-0.0027, +0.0109] tie | +0.0011 [-0.0039, +0.0061] tie |
| mkl3 minus svm_linear_bal (bar) | beta 0.25 | medsiglip-448-v2 | -0.0095 [-0.0189, -0.0003] tie | +0.0016 [-0.0096, +0.0147] tie | +0.0043 [-0.0028, +0.0114] tie | -0.0085 [-0.0203, +0.0038] not separated | -0.0030 [-0.0094, +0.0025] tie |
| mkl3 minus svm_linear_bal (bar) | beta 0.25 | rad-dino | +0.0149 [+0.0064, +0.0239] not separated | +0.0081 [-0.0032, +0.0182] tie | +0.0150 [+0.0014, +0.0296] not separated | +0.0140 [+0.0043, +0.0282] ahead | +0.0130 [+0.0059, +0.0207] ahead |
| q minus rbf | beta 0.25 | medsiglip-448-v2 | +0.0100 [-0.0050, +0.0239] not separated | -0.0049 [-0.0177, +0.0074] tie | +0.0058 [-0.0110, +0.0240] not separated | +0.0113 [+0.0012, +0.0210] not separated | +0.0055 [-0.0030, +0.0134] tie |
| q minus rbf | beta 0.25 | rad-dino | -0.0183 [-0.0303, -0.0056] not separated | -0.0075 [-0.0156, +0.0004] tie | -0.0088 [-0.0335, +0.0195] not separated | -0.0103 [-0.0316, +0.0121] not separated | -0.0112 [-0.0236, +0.0024] not separated |
| mkl2 minus rbf | beta 0.25 | medsiglip-448-v2 | +0.0029 [-0.0093, +0.0154] tie | +0.0036 [-0.0025, +0.0093] tie | +0.0090 [-0.0043, +0.0246] not separated | +0.0034 [-0.0118, +0.0166] tie | +0.0047 [-0.0023, +0.0114] tie |
| mkl2 minus rbf | beta 0.25 | rad-dino | -0.0075 [-0.0159, +0.0006] tie | -0.0008 [-0.0094, +0.0074] tie | +0.0021 [-0.0124, +0.0187] tie | +0.0017 [-0.0146, +0.0181] tie | -0.0011 [-0.0079, +0.0060] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | medsiglip-448-v2 | +0.0069 [-0.0054, +0.0210] not separated | -0.0082 [-0.0194, +0.0075] tie | -0.0026 [-0.0120, +0.0062] tie | -0.0002 [-0.0063, +0.0084] tie | -0.0010 [-0.0077, +0.0058] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | rad-dino | -0.0112 [-0.0263, +0.0035] not separated | -0.0029 [-0.0183, +0.0100] tie | -0.0094 [-0.0240, +0.0038] not separated | -0.0115 [-0.0213, -0.0020] not separated | -0.0087 [-0.0162, -0.0010] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 0.25 | medsiglip-448-v2 | -0.0038 [-0.0139, +0.0047] tie | -0.0035 [-0.0091, +0.0021] tie | -0.0018 [-0.0083, +0.0051] tie | +0.0033 [-0.0035, +0.0112] tie | -0.0015 [-0.0054, +0.0031] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 0.25 | rad-dino | +0.0017 [-0.0046, +0.0085] tie | +0.0049 [-0.0063, +0.0159] tie | +0.0075 [+0.0010, +0.0142] tie | -0.0015 [-0.0070, +0.0041] tie | +0.0032 [-0.0028, +0.0094] tie |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | medsiglip-448-v2 | -0.0002 [-0.0079, +0.0088] tie | +0.0003 [-0.0095, +0.0126] tie | +0.0006 [-0.0051, +0.0062] tie | -0.0081 [-0.0183, +0.0026] tie | -0.0018 [-0.0052, +0.0023] tie |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | rad-dino | -0.0004 [-0.0076, +0.0074] tie | +0.0037 [-0.0116, +0.0165] tie | +0.0015 [-0.0080, +0.0112] tie | +0.0005 [-0.0080, +0.0094] tie | +0.0013 [-0.0044, +0.0065] tie |
| mkl2 minus lin (post hoc) | beta 0.25 | medsiglip-448-v2 | -0.0108 [-0.0206, -0.0024] not separated | +0.0050 [-0.0055, +0.0166] tie | +0.0014 [-0.0060, +0.0087] tie | -0.0046 [-0.0139, +0.0056] tie | -0.0023 [-0.0072, +0.0018] tie |
| mkl2 minus lin (post hoc) | beta 0.25 | rad-dino | +0.0125 [+0.0046, +0.0210] not separated | +0.0116 [-0.0041, +0.0240] not separated | +0.0184 [+0.0065, +0.0319] not separated | +0.0105 [-0.0037, +0.0289] not separated | +0.0132 [+0.0055, +0.0216] ahead |

## Issue 55: every row ahead or behind, any metric

| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| beta 1 | f1 | mkl3 minus lin | rad-dino | all q | +0.0158 | [+0.0067, +0.0251] | 8 / 1 | 0.0312 | ahead |
| beta 1 | f1 | mkl3 minus svm_linear_bal (bar) | rad-dino | all q | +0.0158 | [+0.0067, +0.0251] | 8 / 1 | 0.0312 | ahead |
| beta 1 | f1 | mkl2 minus lin (post hoc) | rad-dino | all q | +0.0132 | [+0.0055, +0.0216] | 8 / 1 | 0.0312 | ahead |
| beta 1 | auc | mkl3 minus rbf | medsiglip-448-v2 | all q | +0.0104 | [+0.0067, +0.0145] | 10 / 0 | 0.0039 | ahead |
| beta 1 | auc | mkl3 minus q | medsiglip-448-v2 | q16 | +0.0161 | [+0.0093, +0.0229] | 9 / 1 | 0.0469 | ahead |
| beta 1 | auc | mkl3 minus q | medsiglip-448-v2 | all q | +0.0093 | [+0.0052, +0.0136] | 9 / 1 | 0.0117 | ahead |
| beta 1 | auc | mkl3 minus svm_rbf_cv (bar) | rad-dino | all q | +0.0027 | [+0.0011, +0.0046] | 9 / 1 | 0.0234 | ahead |
| beta 1 | auc | q minus rbf | medsiglip-448-v2 | q16 | -0.0032 | [-0.0046, -0.0018] | 0 / 10 | 0.0156 | behind |
| beta 1 | auc | mkl2 minus rbf | medsiglip-448-v2 | all q | +0.0113 | [+0.0056, +0.0180] | 10 / 0 | 0.0039 | ahead |
| beta 1 | auc | q minus svm_rbf_cv (bar) (post hoc) | medsiglip-448-v2 | q16 | -0.0170 | [-0.0241, -0.0100] | 0 / 10 | 0.0156 | behind |
| beta 1 | auc | q minus svm_rbf_cv (bar) (post hoc) | medsiglip-448-v2 | all q | -0.0110 | [-0.0177, -0.0041] | 1 / 9 | 0.0352 | behind |
| beta 1 | auc | q minus svm_linear_bal (bar) (post hoc) | medsiglip-448-v2 | q16 | -0.0195 | [-0.0266, -0.0125] | 1 / 9 | 0.0312 | behind |
| beta 1 | auc | q minus svm_linear_bal (bar) (post hoc) | medsiglip-448-v2 | all q | -0.0131 | [-0.0215, -0.0037] | 1 / 9 | 0.0391 | behind |
| beta 1 | auc | mkl2 minus svm_rbf_cv (bar) (post hoc) | rad-dino | all q | +0.0035 | [+0.0017, +0.0055] | 8 / 2 | 0.0234 | ahead |
| beta 0.25 | f1 | mkl3 minus q | rad-dino | q16 | +0.0155 | [+0.0070, +0.0264] | 9 / 1 | 0.0469 | ahead |
| beta 0.25 | f1 | mkl3 minus lin | rad-dino | q16 | +0.0140 | [+0.0043, +0.0282] | 9 / 0 | 0.0312 | ahead |
| beta 0.25 | f1 | mkl3 minus lin | rad-dino | all q | +0.0130 | [+0.0059, +0.0207] | 8 / 1 | 0.0234 | ahead |
| beta 0.25 | f1 | mkl3 minus svm_linear_bal (bar) | rad-dino | q16 | +0.0140 | [+0.0043, +0.0282] | 9 / 0 | 0.0312 | ahead |
| beta 0.25 | f1 | mkl3 minus svm_linear_bal (bar) | rad-dino | all q | +0.0130 | [+0.0059, +0.0207] | 8 / 1 | 0.0234 | ahead |
| beta 0.25 | f1 | mkl2 minus lin (post hoc) | rad-dino | all q | +0.0132 | [+0.0055, +0.0216] | 8 / 1 | 0.0312 | ahead |
| beta 0.25 | auc | mkl3 minus rbf | medsiglip-448-v2 | all q | +0.0110 | [+0.0056, +0.0177] | 10 / 0 | 0.0039 | ahead |
| beta 0.25 | auc | mkl3 minus lin | medsiglip-448-v2 | q16 | -0.0058 | [-0.0102, -0.0019] | 0 / 9 | 0.0312 | behind |
| beta 0.25 | auc | mkl3 minus svm_linear_bal (bar) | medsiglip-448-v2 | q16 | -0.0058 | [-0.0102, -0.0019] | 0 / 9 | 0.0312 | behind |
| beta 0.25 | auc | q minus rbf | medsiglip-448-v2 | all q | +0.0144 | [+0.0070, +0.0222] | 9 / 1 | 0.0195 | ahead |
| beta 0.25 | auc | mkl2 minus rbf | medsiglip-448-v2 | all q | +0.0113 | [+0.0056, +0.0180] | 10 / 0 | 0.0039 | ahead |
| beta 0.25 | auc | mkl2 minus svm_rbf_cv (bar) (post hoc) | rad-dino | all q | +0.0035 | [+0.0017, +0.0055] | 8 / 2 | 0.0234 | ahead |

## Issue 56: outcome by the rule of the runbook

- **pls: outcome O1, the quantum kernel is not ahead of the RBF on the same projected features in any cell.** Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0029 to +0.0110 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 1, tie in 4, not separated in 3 of 8 cells; cell means -0.0150 to +0.0012 F1 (behind: rad-dino q16). Quantum minus linear on the same features: ahead in 1, behind in 0, tie in 6, not separated in 1 of 8 cells; cell means -0.0044 to +0.0170 F1 (ahead: rad-dino q11). Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0655 to +0.0757 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). Quantum minus the balanced linear SVM on PCA features (bar): ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0555 to +0.0648 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0012 to +0.0117 AUC; quantum minus nested CV-tuned RBF: ahead in 0, behind in 8, tie in 0, not separated in 0 of 8 cells; cell means -0.0355 to -0.0056 AUC (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, medsiglip-448-v2 q4, medsiglip-448-v2 q8, rad-dino q11, rad-dino q16, rad-dino q4, rad-dino q8). Quantum kernel, pls minus PCA: ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0627 to +0.0703 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). RBF, pls minus PCA: ahead in 1, behind in 0, tie in 0, not separated in 7 of 8 cells; cell means -0.0666 to +0.0746 F1 (ahead: medsiglip-448-v2 q4). Linear, pls minus PCA: ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0623 to +0.0654 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). Change of the quantum kernel minus change of the RBF: ahead in 1, behind in 0, tie in 2, not separated in 5 of 8 cells; cell means -0.0057 to +0.0220 F1 (ahead: rad-dino q4).
- **lda: outcome O1, the quantum kernel is not ahead of the RBF on the same projected features in any cell.** Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0122 to +0.0023 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 3, tie in 0, not separated in 5 of 8 cells; cell means -0.0372 to -0.0173 F1 (behind: rad-dino q11, rad-dino q16, rad-dino q8). Quantum minus linear on the same features: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0020 to +0.0066 F1. Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 0, behind in 3, tie in 0, not separated in 5 of 8 cells; cell means -0.0624 to +0.0157 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, rad-dino q16). Quantum minus the balanced linear SVM on PCA features (bar): ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0589 to +0.0117 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16). Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 1, behind in 2, tie in 5, not separated in 0 of 8 cells; cell means -0.0060 to +0.0085 AUC (ahead: rad-dino q4) (behind: rad-dino q11, rad-dino q16); quantum minus nested CV-tuned RBF: ahead in 0, behind in 8, tie in 0, not separated in 0 of 8 cells; cell means -0.0571 to -0.0121 AUC (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, medsiglip-448-v2 q4, medsiglip-448-v2 q8, rad-dino q11, rad-dino q16, rad-dino q4, rad-dino q8). Quantum kernel, lda minus PCA: ahead in 0, behind in 1, tie in 0, not separated in 7 of 8 cells; cell means -0.0422 to +0.0103 F1 (behind: medsiglip-448-v2 q11). RBF, lda minus PCA: ahead in 0, behind in 0, tie in 0, not separated in 8 of 8 cells; cell means -0.0456 to +0.0203 F1. Linear, lda minus PCA: ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0577 to +0.0086 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16). Change of the quantum kernel minus change of the RBF: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0100 to +0.0114 F1.
- pls_perm (null arm, projection fitted on permuted training labels): Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0038 to +0.0126 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0169 to +0.0215 F1. Quantum minus linear on the same features: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0201 to +0.0106 F1. Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 0, behind in 3, tie in 0, not separated in 5 of 8 cells; cell means -0.0445 to -0.0031 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, rad-dino q4). Quantum minus the balanced linear SVM on PCA features (bar): ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0334 to -0.0080 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16). Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0052 to +0.0100 AUC; quantum minus nested CV-tuned RBF: ahead in 0, behind in 1, tie in 6, not separated in 1 of 8 cells; cell means -0.0177 to +0.0045 AUC (behind: medsiglip-448-v2 q11). Quantum kernel, pls_perm minus PCA: ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0406 to -0.0071 F1 (behind: rad-dino q4, rad-dino q8). RBF, pls_perm minus PCA: ahead in 0, behind in 1, tie in 0, not separated in 7 of 8 cells; cell means -0.0642 to +0.0020 F1 (behind: rad-dino q4). Linear, pls_perm minus PCA: ahead in 0, behind in 0, tie in 1, not separated in 7 of 8 cells; cell means -0.0361 to -0.0040 F1. Change of the quantum kernel minus change of the RBF: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0104 to +0.0236 F1.
- pca (control, the preprocessing of the issues): Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0110 to +0.0085 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0223 to +0.0077 F1. Quantum minus linear on the same features: ahead in 0, behind in 0, tie in 2, not separated in 6 of 8 cells; cell means -0.0167 to +0.0180 F1. Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0202 to +0.0074 F1. Quantum minus the balanced linear SVM on PCA features (bar): ahead in 0, behind in 0, tie in 2, not separated in 6 of 8 cells; cell means -0.0167 to +0.0180 F1. Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 0, behind in 1, tie in 7, not separated in 0 of 8 cells; cell means -0.0034 to +0.0041 AUC (behind: medsiglip-448-v2 q16); quantum minus nested CV-tuned RBF: ahead in 0, behind in 1, tie in 6, not separated in 1 of 8 cells; cell means -0.0156 to +0.0033 AUC (behind: medsiglip-448-v2 q16).

## Issue 56: PCA, PLS, LDA tables, MedSigLIP

| q | projection | f1_q | f1_rbf | f1_lin | f1_rbf_cvn | f1_svm_linear_bal | f1_svm_rbf_cv | auc_q | auc_rbf | auc_lin | g_rbf_to_q | g_lin_to_q | s_q | s_rbf | s_lin | kta_q | kta_rbf | train_minus_test_f1_q | train_minus_test_f1_rbf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | pca | 0.5063 | 0.4978 | 0.5119 | 0.5063 | 0.5119 | 0.5009 | 0.6646 | 0.6605 | 0.6721 | 1.356 | 5.594 | 1.3 | 2.0 | 0.5 | 0.0577 | 0.0551 | 0.013 | 0.035 |
| 4 | pls | 0.5766 | 0.5725 | 0.5772 | 0.5815 |  |  | 0.7500 | 0.7466 | 0.7532 | 1.430 | 6.120 | 2.0 | 2.8 | 0.6 | 0.1277 | 0.1129 | 0.042 | 0.054 |
| 4 | lda | 0.5166 | 0.5181 | 0.5134 | 0.5344 |  |  | 0.6800 | 0.6731 | 0.6867 | 1.378 | 5.892 | 4.0 | 5.7 | 2.1 | 0.2880 | 0.2082 | 0.253 | 0.254 |
| 4 | pls_perm | 0.4978 | 0.4998 | 0.5039 | 0.5024 |  |  | 0.6704 | 0.6604 | 0.6719 | 1.520 | 6.071 | 1.4 | 2.2 | 0.3 | 0.0437 | 0.0465 | 0.021 | 0.038 |
| 8 | pca | 0.5223 | 0.5272 | 0.5258 | 0.5280 | 0.5258 | 0.5305 | 0.6968 | 0.6927 | 0.7079 | 1.175 | 3.714 | 2.7 | 3.3 | 1.3 | 0.0617 | 0.0596 | 0.064 | 0.079 |
| 8 | pls | 0.5607 | 0.5506 | 0.5565 | 0.5595 |  |  | 0.7239 | 0.7222 | 0.7271 | 1.232 | 4.411 | 4.1 | 4.9 | 1.6 | 0.1255 | 0.1147 | 0.110 | 0.135 |
| 8 | lda | 0.5163 | 0.5140 | 0.5097 | 0.5336 |  |  | 0.6797 | 0.6794 | 0.6824 | 1.167 | 3.971 | 5.8 | 7.4 | 3.2 | 0.2355 | 0.1763 | 0.267 | 0.277 |
| 8 | pls_perm | 0.5151 | 0.5189 | 0.5218 | 0.5169 |  |  | 0.6886 | 0.6844 | 0.6934 | 1.272 | 4.358 | 2.6 | 3.3 | 0.9 | 0.0451 | 0.0472 | 0.058 | 0.081 |
| 11 | pca | 0.5488 | 0.5529 | 0.5605 | 0.5618 | 0.5605 | 0.5610 | 0.7294 | 0.7300 | 0.7438 | 1.104 | 2.944 | 4.1 | 4.3 | 1.9 | 0.0668 | 0.0656 | 0.102 | 0.103 |
| 11 | pls | 0.5440 | 0.5359 | 0.5484 | 0.5480 |  |  | 0.7071 | 0.7059 | 0.7092 | 1.143 | 3.535 | 5.7 | 6.1 | 2.5 | 0.1225 | 0.1143 | 0.169 | 0.189 |
| 11 | lda | 0.5091 | 0.5073 | 0.5046 | 0.5463 |  |  | 0.6733 | 0.6773 | 0.6750 | 1.057 | 3.177 | 7.4 | 8.2 | 3.9 | 0.2089 | 0.1668 | 0.292 | 0.296 |
| 11 | pls_perm | 0.5272 | 0.5258 | 0.5368 | 0.5344 |  |  | 0.6989 | 0.6996 | 0.7159 | 1.124 | 3.438 | 3.7 | 4.1 | 1.4 | 0.0489 | 0.0504 | 0.103 | 0.119 |
| 16 | pca | 0.5465 | 0.5552 | 0.5632 | 0.5688 | 0.5632 | 0.5666 | 0.7289 | 0.7320 | 0.7484 | 0.973 | 2.100 | 6.0 | 5.0 | 2.4 | 0.0621 | 0.0599 | 0.180 | 0.138 |
| 16 | pls | 0.5311 | 0.5274 | 0.5280 | 0.5426 |  |  | 0.7009 | 0.7006 | 0.6983 | 1.025 | 2.518 | 8.3 | 7.9 | 3.8 | 0.1178 | 0.1139 | 0.261 | 0.248 |
| 16 | lda | 0.5043 | 0.5165 | 0.5054 | 0.5335 |  |  | 0.6816 | 0.6841 | 0.6744 | 0.926 | 2.229 | 9.9 | 9.0 | 4.9 | 0.1759 | 0.1527 | 0.337 | 0.307 |
| 16 | pls_perm | 0.5377 | 0.5361 | 0.5578 | 0.5546 |  |  | 0.7134 | 0.7186 | 0.7304 | 0.996 | 2.464 | 5.7 | 5.1 | 2.2 | 0.0507 | 0.0512 | 0.182 | 0.160 |

## Issue 56: PCA, PLS, LDA tables, RAD-DINO

| q | projection | f1_q | f1_rbf | f1_lin | f1_rbf_cvn | f1_svm_linear_bal | f1_svm_rbf_cv | auc_q | auc_rbf | auc_lin | g_rbf_to_q | g_lin_to_q | s_q | s_rbf | s_lin | kta_q | kta_rbf | train_minus_test_f1_q | train_minus_test_f1_rbf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | pca | 0.5221 | 0.5330 | 0.5131 | 0.5247 | 0.5131 | 0.5259 | 0.6899 | 0.6885 | 0.6938 | 1.412 | 4.568 | 1.4 | 2.0 | 0.7 | 0.0584 | 0.0527 | 0.015 | 0.015 |
| 4 | pls | 0.5280 | 0.5169 | 0.5181 | 0.5347 |  |  | 0.7065 | 0.6947 | 0.7105 | 1.579 | 6.422 | 4.2 | 4.9 | 1.6 | 0.2458 | 0.2026 | 0.209 | 0.228 |
| 4 | lda | 0.5248 | 0.5244 | 0.5216 | 0.5447 |  |  | 0.7165 | 0.7080 | 0.7200 | 1.379 | 4.683 | 3.4 | 4.7 | 2.1 | 0.3334 | 0.2419 | 0.229 | 0.232 |
| 4 | pls_perm | 0.4814 | 0.4688 | 0.4769 | 0.4599 |  |  | 0.6418 | 0.6347 | 0.6467 | 1.643 | 6.313 | 1.2 | 1.9 | 0.3 | 0.0278 | 0.0286 | 0.006 | 0.042 |
| 8 | pca | 0.5390 | 0.5362 | 0.5238 | 0.5313 | 0.5238 | 0.5317 | 0.7089 | 0.7052 | 0.7077 | 1.206 | 3.051 | 2.5 | 3.0 | 1.2 | 0.0513 | 0.0465 | 0.037 | 0.054 |
| 8 | pls | 0.5052 | 0.5081 | 0.4999 | 0.5202 |  |  | 0.6806 | 0.6784 | 0.6836 | 1.314 | 4.725 | 6.7 | 7.8 | 3.3 | 0.2244 | 0.1892 | 0.296 | 0.308 |
| 8 | lda | 0.5181 | 0.5193 | 0.5163 | 0.5459 |  |  | 0.7125 | 0.7112 | 0.7152 | 1.200 | 3.440 | 4.8 | 6.5 | 3.4 | 0.2740 | 0.1979 | 0.249 | 0.254 |
| 8 | pls_perm | 0.5029 | 0.5005 | 0.4962 | 0.5005 |  |  | 0.6649 | 0.6628 | 0.6616 | 1.342 | 4.255 | 2.1 | 2.9 | 0.7 | 0.0270 | 0.0280 | 0.036 | 0.077 |
| 11 | pca | 0.5447 | 0.5430 | 0.5267 | 0.5497 | 0.5267 | 0.5436 | 0.7120 | 0.7148 | 0.7110 | 1.155 | 2.499 | 3.5 | 3.7 | 1.6 | 0.0489 | 0.0447 | 0.066 | 0.072 |
| 11 | pls | 0.4986 | 0.4994 | 0.4815 | 0.5131 |  |  | 0.6670 | 0.6667 | 0.6703 | 1.160 | 3.638 | 8.2 | 9.1 | 4.3 | 0.2064 | 0.1759 | 0.327 | 0.339 |
| 11 | lda | 0.5179 | 0.5238 | 0.5198 | 0.5475 |  |  | 0.7122 | 0.7146 | 0.7147 | 1.118 | 2.520 | 5.9 | 7.2 | 4.2 | 0.2447 | 0.1825 | 0.265 | 0.260 |
| 11 | pls_perm | 0.5187 | 0.5198 | 0.5081 | 0.5166 |  |  | 0.6837 | 0.6821 | 0.6810 | 1.162 | 3.377 | 3.1 | 3.6 | 1.2 | 0.0295 | 0.0305 | 0.070 | 0.098 |
| 16 | pca | 0.5565 | 0.5581 | 0.5493 | 0.5502 | 0.5493 | 0.5592 | 0.7243 | 0.7276 | 0.7204 | 1.095 | 1.683 | 5.0 | 4.2 | 2.1 | 0.0467 | 0.0433 | 0.118 | 0.084 |
| 16 | pls | 0.4938 | 0.4915 | 0.4870 | 0.5060 |  |  | 0.6608 | 0.6620 | 0.6660 | 1.048 | 2.559 | 10.6 | 10.6 | 5.9 | 0.1764 | 0.1538 | 0.375 | 0.374 |
| 16 | lda | 0.5196 | 0.5250 | 0.5179 | 0.5408 |  |  | 0.7102 | 0.7162 | 0.7139 | 1.045 | 1.712 | 7.7 | 8.0 | 5.2 | 0.2144 | 0.1686 | 0.293 | 0.269 |
| 16 | pls_perm | 0.5324 | 0.5351 | 0.5341 | 0.5360 |  |  | 0.7033 | 0.7055 | 0.7039 | 1.014 | 2.401 | 4.7 | 4.4 | 1.8 | 0.0322 | 0.0332 | 0.149 | 0.132 |

## Issue 56: paired comparison (test F1)

| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |
|---|---|---|---|---|---|---|---|
| q minus rbf, same features | pca | medsiglip-448-v2 | +0.0085 [-0.0024, +0.0220] not separated | -0.0049 [-0.0134, +0.0031] tie | -0.0041 [-0.0154, +0.0066] tie | -0.0087 [-0.0186, +0.0001] tie | -0.0023 [-0.0063, +0.0016] tie |
| q minus rbf, same features | pca | rad-dino | -0.0110 [-0.0187, -0.0021] tie | +0.0028 [-0.0056, +0.0116] tie | +0.0017 [-0.0078, +0.0104] tie | -0.0016 [-0.0162, +0.0147] tie | -0.0020 [-0.0080, +0.0044] tie |
| q minus lin, same features | pca | medsiglip-448-v2 | -0.0056 [-0.0176, +0.0065] tie | -0.0035 [-0.0181, +0.0104] tie | -0.0118 [-0.0280, +0.0044] not separated | -0.0167 [-0.0349, +0.0012] not separated | -0.0094 [-0.0180, -0.0004] tie |
| q minus lin, same features | pca | rad-dino | +0.0090 [-0.0003, +0.0220] not separated | +0.0152 [+0.0003, +0.0279] not separated | +0.0180 [-0.0048, +0.0424] not separated | +0.0072 [-0.0151, +0.0346] not separated | +0.0123 [-0.0018, +0.0280] not separated |
| q minus nested CV-tuned rbf, same features | pca | medsiglip-448-v2 | +0.0000 [-0.0077, +0.0083] tie | -0.0058 [-0.0148, +0.0044] tie | -0.0130 [-0.0258, -0.0003] not separated | -0.0223 [-0.0386, -0.0081] not separated | -0.0103 [-0.0182, -0.0024] tie |
| q minus nested CV-tuned rbf, same features | pca | rad-dino | -0.0026 [-0.0100, +0.0042] tie | +0.0077 [-0.0014, +0.0161] tie | -0.0050 [-0.0176, +0.0085] tie | +0.0062 [-0.0127, +0.0268] not separated | +0.0016 [-0.0053, +0.0097] tie |
| q minus svm_rbf_cv on PCA (bar) | pca | medsiglip-448-v2 | +0.0054 [-0.0026, +0.0137] tie | -0.0082 [-0.0194, +0.0036] tie | -0.0122 [-0.0247, +0.0008] not separated | -0.0202 [-0.0358, -0.0063] not separated | -0.0088 [-0.0180, +0.0002] tie |
| q minus svm_rbf_cv on PCA (bar) | pca | rad-dino | -0.0038 [-0.0131, +0.0048] tie | +0.0074 [-0.0031, +0.0174] tie | +0.0011 [-0.0152, +0.0209] not separated | -0.0028 [-0.0159, +0.0124] tie | +0.0005 [-0.0079, +0.0106] tie |
| q minus svm_linear_bal on PCA (bar) | pca | medsiglip-448-v2 | -0.0056 [-0.0176, +0.0065] tie | -0.0035 [-0.0181, +0.0104] tie | -0.0118 [-0.0280, +0.0044] not separated | -0.0167 [-0.0349, +0.0012] not separated | -0.0094 [-0.0180, -0.0004] tie |
| q minus svm_linear_bal on PCA (bar) | pca | rad-dino | +0.0090 [-0.0003, +0.0220] not separated | +0.0152 [+0.0003, +0.0279] not separated | +0.0180 [-0.0048, +0.0424] not separated | +0.0072 [-0.0151, +0.0346] not separated | +0.0123 [-0.0018, +0.0280] not separated |
| q minus rbf, same features | pls | medsiglip-448-v2 | +0.0042 [-0.0037, +0.0118] tie | +0.0101 [+0.0038, +0.0168] tie | +0.0081 [-0.0004, +0.0149] tie | +0.0036 [-0.0029, +0.0110] tie | +0.0065 [+0.0039, +0.0093] ahead |
| q minus rbf, same features | pls | rad-dino | +0.0110 [+0.0050, +0.0164] tie | -0.0029 [-0.0106, +0.0048] tie | -0.0009 [-0.0059, +0.0040] tie | +0.0022 [-0.0076, +0.0128] tie | +0.0024 [-0.0022, +0.0073] tie |
| q minus lin, same features | pls | medsiglip-448-v2 | -0.0006 [-0.0114, +0.0094] tie | +0.0042 [-0.0039, +0.0145] tie | -0.0044 [-0.0222, +0.0138] not separated | +0.0031 [-0.0116, +0.0183] tie | +0.0006 [-0.0087, +0.0092] tie |
| q minus lin, same features | pls | rad-dino | +0.0098 [+0.0055, +0.0144] tie | +0.0054 [-0.0027, +0.0124] tie | +0.0170 [+0.0116, +0.0229] ahead | +0.0068 [-0.0027, +0.0169] tie | +0.0098 [+0.0062, +0.0136] ahead |
| q minus nested CV-tuned rbf, same features | pls | medsiglip-448-v2 | -0.0048 [-0.0132, +0.0042] tie | +0.0012 [-0.0114, +0.0139] tie | -0.0040 [-0.0142, +0.0077] tie | -0.0115 [-0.0278, +0.0033] not separated | -0.0048 [-0.0114, +0.0022] tie |
| q minus nested CV-tuned rbf, same features | pls | rad-dino | -0.0067 [-0.0181, +0.0050] tie | -0.0150 [-0.0307, +0.0002] not separated | -0.0145 [-0.0264, -0.0030] not separated | -0.0122 [-0.0202, -0.0053] behind | -0.0121 [-0.0208, -0.0043] behind |
| q minus svm_rbf_cv on PCA (bar) | pls | medsiglip-448-v2 | +0.0757 [+0.0566, +0.0939] ahead | +0.0303 [+0.0073, +0.0522] not separated | -0.0170 [-0.0409, +0.0049] not separated | -0.0356 [-0.0634, -0.0104] not separated | +0.0134 [-0.0011, +0.0287] not separated |
| q minus svm_rbf_cv on PCA (bar) | pls | rad-dino | +0.0020 [-0.0234, +0.0260] not separated | -0.0264 [-0.0514, +0.0015] not separated | -0.0450 [-0.0673, -0.0213] not separated | -0.0655 [-0.0795, -0.0494] behind | -0.0337 [-0.0520, -0.0127] behind |
| q minus svm_linear_bal on PCA (bar) | pls | medsiglip-448-v2 | +0.0648 [+0.0493, +0.0815] ahead | +0.0350 [+0.0099, +0.0615] not separated | -0.0166 [-0.0412, +0.0063] not separated | -0.0321 [-0.0623, -0.0040] not separated | +0.0128 [-0.0057, +0.0319] not separated |
| q minus svm_linear_bal on PCA (bar) | pls | rad-dino | +0.0149 [-0.0117, +0.0394] not separated | -0.0186 [-0.0448, +0.0101] not separated | -0.0281 [-0.0473, -0.0069] not separated | -0.0555 [-0.0745, -0.0357] behind | -0.0218 [-0.0417, -0.0005] not separated |
| q: projection minus PCA | pls | medsiglip-448-v2 | +0.0703 [+0.0524, +0.0870] ahead | +0.0385 [+0.0142, +0.0622] not separated | -0.0048 [-0.0313, +0.0215] not separated | -0.0154 [-0.0482, +0.0150] not separated | +0.0221 [+0.0055, +0.0410] not separated |
| q: projection minus PCA | pls | rad-dino | +0.0059 [-0.0200, +0.0289] not separated | -0.0338 [-0.0554, -0.0102] not separated | -0.0461 [-0.0718, -0.0169] not separated | -0.0627 [-0.0873, -0.0373] behind | -0.0342 [-0.0548, -0.0113] not separated |
| rbf: projection minus PCA | pls | medsiglip-448-v2 | +0.0746 [+0.0511, +0.0986] ahead | +0.0234 [-0.0001, +0.0477] not separated | -0.0170 [-0.0441, +0.0112] not separated | -0.0278 [-0.0557, -0.0019] not separated | +0.0133 [-0.0051, +0.0343] not separated |
| rbf: projection minus PCA | pls | rad-dino | -0.0161 [-0.0464, +0.0104] not separated | -0.0281 [-0.0479, -0.0064] not separated | -0.0436 [-0.0737, -0.0079] not separated | -0.0666 [-0.0951, -0.0323] not separated | -0.0386 [-0.0611, -0.0125] not separated |
| lin: projection minus PCA | pls | medsiglip-448-v2 | +0.0654 [+0.0451, +0.0859] ahead | +0.0308 [+0.0109, +0.0511] not separated | -0.0121 [-0.0251, +0.0011] not separated | -0.0352 [-0.0594, -0.0123] not separated | +0.0122 [-0.0012, +0.0279] not separated |
| lin: projection minus PCA | pls | rad-dino | +0.0051 [-0.0217, +0.0279] not separated | -0.0240 [-0.0483, +0.0032] not separated | -0.0452 [-0.0657, -0.0222] not separated | -0.0623 [-0.0863, -0.0377] behind | -0.0316 [-0.0522, -0.0097] not separated |
| change of q minus change of rbf | pls | medsiglip-448-v2 | -0.0043 [-0.0166, +0.0071] tie | +0.0151 [+0.0060, +0.0247] not separated | +0.0122 [+0.0008, +0.0236] not separated | +0.0123 [+0.0006, +0.0256] not separated | +0.0088 [+0.0042, +0.0131] ahead |
| change of q minus change of rbf | pls | rad-dino | +0.0220 [+0.0121, +0.0324] ahead | -0.0057 [-0.0204, +0.0084] not separated | -0.0026 [-0.0129, +0.0077] tie | +0.0039 [-0.0131, +0.0210] not separated | +0.0044 [-0.0033, +0.0118] tie |
| q minus rbf, same features | lda | medsiglip-448-v2 | -0.0015 [-0.0094, +0.0063] tie | +0.0023 [-0.0039, +0.0094] tie | +0.0017 [-0.0045, +0.0090] tie | -0.0122 [-0.0215, -0.0039] not separated | -0.0024 [-0.0057, +0.0014] tie |
| q minus rbf, same features | lda | rad-dino | +0.0004 [-0.0041, +0.0058] tie | -0.0011 [-0.0099, +0.0075] tie | -0.0059 [-0.0143, +0.0012] tie | -0.0055 [-0.0107, -0.0004] tie | -0.0030 [-0.0067, +0.0011] tie |
| q minus lin, same features | lda | medsiglip-448-v2 | +0.0032 [-0.0039, +0.0107] tie | +0.0066 [-0.0043, +0.0206] not separated | +0.0045 [-0.0048, +0.0133] tie | -0.0012 [-0.0158, +0.0131] tie | +0.0033 [-0.0055, +0.0120] tie |
| q minus lin, same features | lda | rad-dino | +0.0031 [-0.0035, +0.0091] tie | +0.0018 [-0.0067, +0.0101] tie | -0.0020 [-0.0063, +0.0025] tie | +0.0016 [-0.0045, +0.0085] tie | +0.0012 [-0.0031, +0.0052] tie |
| q minus nested CV-tuned rbf, same features | lda | medsiglip-448-v2 | -0.0178 [-0.0403, +0.0047] not separated | -0.0173 [-0.0382, +0.0062] not separated | -0.0372 [-0.0574, -0.0146] not separated | -0.0292 [-0.0516, -0.0087] not separated | -0.0254 [-0.0430, -0.0067] behind |
| q minus nested CV-tuned rbf, same features | lda | rad-dino | -0.0199 [-0.0327, -0.0072] not separated | -0.0278 [-0.0393, -0.0149] behind | -0.0297 [-0.0386, -0.0208] behind | -0.0213 [-0.0297, -0.0133] behind | -0.0247 [-0.0335, -0.0162] behind |
| q minus svm_rbf_cv on PCA (bar) | lda | medsiglip-448-v2 | +0.0157 [-0.0118, +0.0422] not separated | -0.0142 [-0.0488, +0.0209] not separated | -0.0519 [-0.0675, -0.0377] behind | -0.0624 [-0.0754, -0.0496] behind | -0.0282 [-0.0475, -0.0101] behind |
| q minus svm_rbf_cv on PCA (bar) | lda | rad-dino | -0.0012 [-0.0227, +0.0186] not separated | -0.0135 [-0.0446, +0.0145] not separated | -0.0257 [-0.0530, +0.0010] not separated | -0.0397 [-0.0560, -0.0234] behind | -0.0200 [-0.0434, +0.0016] not separated |
| q minus svm_linear_bal on PCA (bar) | lda | medsiglip-448-v2 | +0.0047 [-0.0270, +0.0367] not separated | -0.0095 [-0.0394, +0.0209] not separated | -0.0515 [-0.0642, -0.0392] behind | -0.0589 [-0.0737, -0.0444] behind | -0.0288 [-0.0479, -0.0093] not separated |
| q minus svm_linear_bal on PCA (bar) | lda | rad-dino | +0.0117 [-0.0127, +0.0355] not separated | -0.0057 [-0.0366, +0.0226] not separated | -0.0088 [-0.0332, +0.0122] not separated | -0.0297 [-0.0512, -0.0095] not separated | -0.0081 [-0.0321, +0.0130] not separated |
| q: projection minus PCA | lda | medsiglip-448-v2 | +0.0103 [-0.0179, +0.0381] not separated | -0.0060 [-0.0339, +0.0209] not separated | -0.0397 [-0.0576, -0.0210] behind | -0.0422 [-0.0654, -0.0166] not separated | -0.0194 [-0.0394, -0.0000] not separated |
| q: projection minus PCA | lda | rad-dino | +0.0027 [-0.0195, +0.0224] not separated | -0.0209 [-0.0520, +0.0068] not separated | -0.0268 [-0.0529, +0.0010] not separated | -0.0369 [-0.0630, -0.0115] not separated | -0.0205 [-0.0449, +0.0029] not separated |
| rbf: projection minus PCA | lda | medsiglip-448-v2 | +0.0203 [-0.0027, +0.0449] not separated | -0.0132 [-0.0438, +0.0164] not separated | -0.0456 [-0.0686, -0.0217] not separated | -0.0387 [-0.0614, -0.0171] not separated | -0.0193 [-0.0387, +0.0006] not separated |
| rbf: projection minus PCA | lda | rad-dino | -0.0087 [-0.0322, +0.0123] not separated | -0.0170 [-0.0442, +0.0066] not separated | -0.0192 [-0.0450, +0.0090] not separated | -0.0331 [-0.0636, +0.0010] not separated | -0.0195 [-0.0430, +0.0047] not separated |
| lin: projection minus PCA | lda | medsiglip-448-v2 | +0.0016 [-0.0307, +0.0324] not separated | -0.0161 [-0.0442, +0.0102] not separated | -0.0559 [-0.0712, -0.0416] behind | -0.0577 [-0.0706, -0.0441] behind | -0.0321 [-0.0524, -0.0125] behind |
| lin: projection minus PCA | lda | rad-dino | +0.0086 [-0.0198, +0.0350] not separated | -0.0076 [-0.0338, +0.0177] not separated | -0.0069 [-0.0309, +0.0149] not separated | -0.0313 [-0.0539, -0.0093] not separated | -0.0093 [-0.0333, +0.0127] not separated |
| change of q minus change of rbf | lda | medsiglip-448-v2 | -0.0100 [-0.0240, +0.0029] not separated | +0.0072 [-0.0019, +0.0177] tie | +0.0058 [-0.0100, +0.0230] not separated | -0.0035 [-0.0134, +0.0061] tie | -0.0001 [-0.0049, +0.0058] tie |
| change of q minus change of rbf | lda | rad-dino | +0.0114 [+0.0045, +0.0184] tie | -0.0039 [-0.0186, +0.0100] tie | -0.0076 [-0.0129, -0.0015] tie | -0.0038 [-0.0213, +0.0125] not separated | -0.0010 [-0.0063, +0.0042] tie |
| q minus rbf, same features | pls_perm | medsiglip-448-v2 | -0.0020 [-0.0111, +0.0069] tie | -0.0038 [-0.0128, +0.0053] tie | +0.0014 [-0.0117, +0.0150] tie | +0.0016 [-0.0056, +0.0090] tie | -0.0007 [-0.0067, +0.0059] tie |
| q minus rbf, same features | pls_perm | rad-dino | +0.0126 [-0.0031, +0.0270] not separated | +0.0024 [-0.0096, +0.0129] tie | -0.0010 [-0.0049, +0.0030] tie | -0.0027 [-0.0165, +0.0106] tie | +0.0028 [-0.0047, +0.0098] tie |
| q minus lin, same features | pls_perm | medsiglip-448-v2 | -0.0060 [-0.0172, +0.0078] tie | -0.0066 [-0.0188, +0.0048] tie | -0.0096 [-0.0200, -0.0010] not separated | -0.0201 [-0.0338, -0.0063] not separated | -0.0106 [-0.0169, -0.0046] behind |
| q minus lin, same features | pls_perm | rad-dino | +0.0045 [-0.0059, +0.0161] tie | +0.0067 [-0.0068, +0.0185] tie | +0.0106 [-0.0104, +0.0327] not separated | -0.0017 [-0.0271, +0.0259] not separated | +0.0050 [-0.0070, +0.0165] tie |
| q minus nested CV-tuned rbf, same features | pls_perm | medsiglip-448-v2 | -0.0046 [-0.0134, +0.0035] tie | -0.0018 [-0.0167, +0.0109] tie | -0.0073 [-0.0200, +0.0046] not separated | -0.0169 [-0.0278, -0.0045] not separated | -0.0076 [-0.0132, -0.0020] tie |
| q minus nested CV-tuned rbf, same features | pls_perm | rad-dino | +0.0215 [+0.0024, +0.0485] not separated | +0.0024 [-0.0065, +0.0111] tie | +0.0021 [-0.0132, +0.0203] not separated | -0.0036 [-0.0233, +0.0169] not separated | +0.0056 [-0.0053, +0.0166] tie |
| q minus svm_rbf_cv on PCA (bar) | pls_perm | medsiglip-448-v2 | -0.0031 [-0.0296, +0.0283] not separated | -0.0153 [-0.0395, +0.0098] not separated | -0.0338 [-0.0440, -0.0226] behind | -0.0289 [-0.0436, -0.0152] behind | -0.0203 [-0.0332, -0.0078] behind |
| q minus svm_rbf_cv on PCA (bar) | pls_perm | rad-dino | -0.0445 [-0.0647, -0.0255] behind | -0.0287 [-0.0431, -0.0130] not separated | -0.0249 [-0.0520, -0.0029] not separated | -0.0269 [-0.0437, -0.0087] not separated | -0.0313 [-0.0471, -0.0164] behind |
| q minus svm_linear_bal on PCA (bar) | pls_perm | medsiglip-448-v2 | -0.0140 [-0.0351, +0.0077] not separated | -0.0107 [-0.0293, +0.0045] not separated | -0.0334 [-0.0439, -0.0230] behind | -0.0255 [-0.0474, -0.0076] behind | -0.0209 [-0.0357, -0.0094] behind |
| q minus svm_linear_bal on PCA (bar) | pls_perm | rad-dino | -0.0316 [-0.0489, -0.0146] not separated | -0.0209 [-0.0402, -0.0008] not separated | -0.0080 [-0.0370, +0.0196] not separated | -0.0169 [-0.0376, +0.0041] not separated | -0.0194 [-0.0369, -0.0036] not separated |
| q: projection minus PCA | pls_perm | medsiglip-448-v2 | -0.0085 [-0.0321, +0.0179] not separated | -0.0071 [-0.0316, +0.0156] not separated | -0.0216 [-0.0375, -0.0045] not separated | -0.0088 [-0.0304, +0.0149] not separated | -0.0115 [-0.0251, +0.0017] not separated |
| q: projection minus PCA | pls_perm | rad-dino | -0.0406 [-0.0561, -0.0254] behind | -0.0361 [-0.0545, -0.0179] behind | -0.0260 [-0.0531, -0.0030] not separated | -0.0241 [-0.0455, -0.0029] not separated | -0.0317 [-0.0481, -0.0158] behind |
| rbf: projection minus PCA | pls_perm | medsiglip-448-v2 | +0.0020 [-0.0210, +0.0297] not separated | -0.0083 [-0.0284, +0.0119] not separated | -0.0271 [-0.0467, -0.0060] not separated | -0.0191 [-0.0373, -0.0013] not separated | -0.0131 [-0.0236, -0.0032] behind |
| rbf: projection minus PCA | pls_perm | rad-dino | -0.0642 [-0.0766, -0.0512] behind | -0.0357 [-0.0565, -0.0144] not separated | -0.0233 [-0.0466, -0.0046] not separated | -0.0230 [-0.0395, -0.0063] not separated | -0.0365 [-0.0498, -0.0232] behind |
| lin: projection minus PCA | pls_perm | medsiglip-448-v2 | -0.0080 [-0.0249, +0.0094] not separated | -0.0040 [-0.0179, +0.0068] tie | -0.0238 [-0.0351, -0.0103] not separated | -0.0054 [-0.0212, +0.0101] not separated | -0.0103 [-0.0212, -0.0016] not separated |
| lin: projection minus PCA | pls_perm | rad-dino | -0.0361 [-0.0518, -0.0187] not separated | -0.0276 [-0.0473, -0.0082] not separated | -0.0186 [-0.0329, -0.0051] not separated | -0.0152 [-0.0337, +0.0026] not separated | -0.0244 [-0.0365, -0.0126] behind |
| change of q minus change of rbf | pls_perm | medsiglip-448-v2 | -0.0104 [-0.0241, +0.0040] not separated | +0.0011 [-0.0134, +0.0158] tie | +0.0055 [-0.0143, +0.0272] not separated | +0.0103 [-0.0041, +0.0250] not separated | +0.0016 [-0.0056, +0.0089] tie |
| change of q minus change of rbf | pls_perm | rad-dino | +0.0236 [+0.0089, +0.0378] not separated | -0.0004 [-0.0161, +0.0139] tie | -0.0027 [-0.0101, +0.0060] tie | -0.0011 [-0.0176, +0.0158] tie | +0.0048 [-0.0049, +0.0153] tie |

## Issue 56: rows ahead or behind for the same-features contrasts, any metric

| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| pls | f1 | q minus rbf, same features | medsiglip-448-v2 | all q | +0.0065 | [+0.0039, +0.0093] | 10 / 0 | 0.0039 | ahead |
| pls | f1 | q minus lin, same features | rad-dino | q11 | +0.0170 | [+0.0116, +0.0229] | 10 / 0 | 0.0156 | ahead |
| pls | f1 | q minus lin, same features | rad-dino | all q | +0.0098 | [+0.0062, +0.0136] | 10 / 0 | 0.0039 | ahead |
| pls | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0122 | [-0.0202, -0.0053] | 1 / 9 | 0.0469 | behind |
| pls | f1 | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0121 | [-0.0208, -0.0043] | 2 / 8 | 0.0469 | behind |
| pls | f1 | change of q minus change of rbf | medsiglip-448-v2 | all q | +0.0088 | [+0.0042, +0.0131] | 8 / 2 | 0.0234 | ahead |
| pls | f1 | change of q minus change of rbf | rad-dino | q4 | +0.0220 | [+0.0121, +0.0324] | 9 / 1 | 0.0312 | ahead |
| lda | f1 | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0254 | [-0.0430, -0.0067] | 3 / 7 | 0.0352 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0278 | [-0.0393, -0.0149] | 1 / 9 | 0.0352 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0297 | [-0.0386, -0.0208] | 0 / 10 | 0.0156 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0213 | [-0.0297, -0.0133] | 0 / 10 | 0.0156 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0247 | [-0.0335, -0.0162] | 0 / 10 | 0.0039 | behind |
| lda | f1 | change of q minus change of lin | medsiglip-448-v2 | all q | +0.0126 | [+0.0095, +0.0159] | 10 / 0 | 0.0039 | ahead |
| pls_perm | f1 | q minus lin, same features | medsiglip-448-v2 | all q | -0.0106 | [-0.0169, -0.0046] | 2 / 8 | 0.0156 | behind |
| pca | auc | q minus rbf, same features | medsiglip-448-v2 | q16 | -0.0031 | [-0.0046, -0.0018] | 0 / 10 | 0.0156 | behind |
| pca | auc | q minus lin, same features | medsiglip-448-v2 | q16 | -0.0195 | [-0.0266, -0.0125] | 1 / 9 | 0.0312 | behind |
| pca | auc | q minus lin, same features | medsiglip-448-v2 | all q | -0.0132 | [-0.0215, -0.0038] | 1 / 9 | 0.0391 | behind |
| pca | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0156 | [-0.0240, -0.0083] | 0 / 10 | 0.0156 | behind |
| pca | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0111 | [-0.0180, -0.0047] | 1 / 9 | 0.0195 | behind |
| pls | auc | q minus rbf, same features | rad-dino | all q | +0.0032 | [+0.0019, +0.0045] | 9 / 1 | 0.0078 | ahead |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q4 | -0.0056 | [-0.0100, -0.0014] | 3 / 7 | 0.0371 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q8 | -0.0144 | [-0.0225, -0.0079] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0203 | [-0.0315, -0.0115] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0252 | [-0.0371, -0.0140] | 1 / 9 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0164 | [-0.0241, -0.0106] | 0 / 10 | 0.0039 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0168 | [-0.0251, -0.0084] | 1 / 9 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0259 | [-0.0348, -0.0173] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0355 | [-0.0459, -0.0256] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0303 | [-0.0385, -0.0228] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0271 | [-0.0354, -0.0194] | 0 / 10 | 0.0039 | behind |
| pls | auc | change of q minus change of lin | medsiglip-448-v2 | q16 | +0.0221 | [+0.0152, +0.0279] | 9 / 1 | 0.0312 | ahead |
| pls | auc | change of q minus change of lin | medsiglip-448-v2 | all q | +0.0117 | [+0.0057, +0.0173] | 9 / 1 | 0.0195 | ahead |
| lda | auc | q minus rbf, same features | rad-dino | q4 | +0.0085 | [+0.0032, +0.0152] | 9 / 1 | 0.0469 | ahead |
| lda | auc | q minus rbf, same features | rad-dino | q11 | -0.0024 | [-0.0036, -0.0013] | 1 / 9 | 0.0410 | behind |
| lda | auc | q minus rbf, same features | rad-dino | q16 | -0.0060 | [-0.0080, -0.0042] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q4 | -0.0336 | [-0.0444, -0.0219] | 1 / 9 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q8 | -0.0374 | [-0.0465, -0.0287] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0571 | [-0.0640, -0.0508] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0475 | [-0.0571, -0.0376] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0439 | [-0.0522, -0.0359] | 0 / 10 | 0.0039 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0121 | [-0.0191, -0.0051] | 2 / 8 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0244 | [-0.0327, -0.0151] | 1 / 9 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0236 | [-0.0331, -0.0151] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0266 | [-0.0379, -0.0160] | 1 / 9 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0217 | [-0.0298, -0.0140] | 0 / 10 | 0.0039 | behind |
| lda | auc | change of q minus change of lin | medsiglip-448-v2 | q16 | +0.0267 | [+0.0178, +0.0350] | 10 / 0 | 0.0156 | ahead |
| pls_perm | auc | q minus lin, same features | medsiglip-448-v2 | q11 | -0.0170 | [-0.0259, -0.0089] | 1 / 9 | 0.0312 | behind |
| pls_perm | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0146 | [-0.0234, -0.0073] | 1 / 9 | 0.0469 | behind |
| pls_perm | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0104 | [-0.0160, -0.0052] | 0 / 10 | 0.0039 | behind |
| pls | acc | q minus rbf, same features | medsiglip-448-v2 | all q | +0.0060 | [+0.0025, +0.0099] | 7 / 2 | 0.0312 | ahead |
| pls | acc | q minus lin, same features | rad-dino | q11 | +0.0147 | [+0.0101, +0.0194] | 9 / 0 | 0.0312 | ahead |
| pls | acc | q minus lin, same features | rad-dino | all q | +0.0066 | [+0.0041, +0.0091] | 9 / 0 | 0.0078 | ahead |
| pls | acc | change of q minus change of rbf | medsiglip-448-v2 | all q | +0.0065 | [+0.0025, +0.0102] | 8 / 2 | 0.0352 | ahead |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q4 | -0.0185 | [-0.0320, -0.0051] | 2 / 7 | 0.0352 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q8 | -0.0299 | [-0.0399, -0.0181] | 1 / 9 | 0.0234 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0446 | [-0.0539, -0.0353] | 0 / 10 | 0.0156 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0274 | [-0.0429, -0.0135] | 0 / 9 | 0.0234 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0301 | [-0.0387, -0.0222] | 0 / 10 | 0.0039 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0206 | [-0.0312, -0.0110] | 0 / 9 | 0.0234 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0265 | [-0.0400, -0.0147] | 1 / 9 | 0.0234 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0223 | [-0.0329, -0.0122] | 0 / 8 | 0.0234 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0198 | [-0.0282, -0.0122] | 0 / 10 | 0.0156 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0223 | [-0.0311, -0.0145] | 0 / 10 | 0.0039 | behind |
| lda | acc | change of q minus change of lin | medsiglip-448-v2 | q11 | +0.0269 | [+0.0160, +0.0379] | 9 / 0 | 0.0312 | ahead |
| lda | acc | change of q minus change of lin | medsiglip-448-v2 | all q | +0.0099 | [+0.0054, +0.0144] | 8 / 2 | 0.0156 | ahead |

## Issue 56: leakage check

| projection | units | fit_rows_equal_train | max_train_projection_diff | pca_arm_maxdiff_vs_control | train_minus_test_f1_q | train_minus_test_f1_rbf | train_minus_test_f1_lin |
|---|---|---|---|---|---|---|---|
| pca | 80 | 80 | 0.0e+00 | 0.0e+00 | 0.074 | 0.072 | 0.018 |
| pls | 80 | 80 | 0.0e+00 |  | 0.223 | 0.234 | 0.197 |
| lda | 80 | 80 | 0.0e+00 |  | 0.273 | 0.269 | 0.250 |
| pls_perm | 80 | 80 | 0.0e+00 |  | 0.078 | 0.093 | 0.007 |

## Issue 57: outcome by the rule of the runbook

- **rule cv (cross-validated F1): outcome O1, no lift above the balanced RBF in any cell.** Features switched off: 0.45 of q on average (share 0.046 of all features over 80 searches). Per-feature quantum minus balanced RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0125 to +0.0066 F1. Per-feature minus global bandwidth, same rule: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0057 to +0.0090 F1. Per-feature minus the kernel of the paper (beta 1): ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0074 to +0.0153 F1. Per-feature quantum minus per-feature RBF, same rule: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means +0.0006 to +0.0164 F1. Per-feature RBF minus balanced RBF: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0171 to +0.0009 F1. Per-feature quantum minus the CV-tuned RBF (bar): ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0054 to +0.0039 F1. Per-feature quantum minus the balanced linear SVM (bar): ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0127 to +0.0174 F1. Same rule on AUC: per-feature quantum minus balanced RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0067 to +0.0141 AUC; per-feature quantum minus per-feature RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means +0.0035 to +0.0157 AUC.
- **rule kta (kernel-target alignment): outcome O1, no lift above the balanced RBF in any cell.** Features switched off: 2.29 of q on average (share 0.235 of all features over 80 searches). Per-feature quantum minus balanced RBF: ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0175 to +0.0157 F1. Per-feature minus global bandwidth, same rule: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0106 to +0.0166 F1. Per-feature minus the kernel of the paper (beta 1): ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0159 to +0.0236 F1. Per-feature quantum minus per-feature RBF, same rule: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0097 to +0.0182 F1. Per-feature RBF minus balanced RBF: ahead in 0, behind in 1, tie in 4, not separated in 3 of 8 cells; cell means -0.0192 to +0.0044 F1 (behind: rad-dino q8). Per-feature quantum minus the CV-tuned RBF (bar): ahead in 0, behind in 1, tie in 6, not separated in 1 of 8 cells; cell means -0.0187 to +0.0076 F1 (behind: rad-dino q16). Per-feature quantum minus the balanced linear SVM (bar): ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0140 to +0.0127 F1. Same rule on AUC: per-feature quantum minus balanced RBF: ahead in 1, behind in 0, tie in 4, not separated in 3 of 8 cells; cell means -0.0141 to +0.0127 AUC (ahead: medsiglip-448-v2 q4); per-feature quantum minus per-feature RBF: ahead in 2, behind in 0, tie in 6, not separated in 0 of 8 cells; cell means -0.0007 to +0.0138 AUC (ahead: medsiglip-448-v2 q11, medsiglip-448-v2 q16).

## Issue 57: bandwidth profiles, quantum kernel

| rule | encoder | q | n | mean value per feature (1 to q) | share of seeds switched off per feature | mean number switched off | global value chosen (value:seeds) | criterion start | criterion final | criterion global | evaluations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cv | medsiglip-448-v2 | 4 | 10 | 0.35 0.55 0.60 0.35 | 0.0 0.0 0.1 0.2 | 0.30 | 0.25:6 0.5:1 1:3 2:0 | 0.5060 | 0.5205 | 0.5153 | 28 |
| cv | medsiglip-448-v2 | 8 | 10 | 0.68 0.80 0.38 0.42 0.55 0.47 0.47 0.55 | 0.0 0.0 0.1 0.1 0.0 0.1 0.0 0.0 | 0.30 | 0.25:5 0.5:3 1:2 2:0 | 0.5386 | 0.5486 | 0.5422 | 49 |
| cv | medsiglip-448-v2 | 11 | 10 | 0.50 0.68 0.47 0.38 0.60 0.55 0.42 0.55 0.55 0.50 0.72 | 0.0 0.0 0.2 0.2 0.0 0.1 0.1 0.0 0.0 0.0 0.0 | 0.60 | 0.25:3 0.5:6 1:1 2:0 | 0.5732 | 0.5871 | 0.5752 | 78 |
| cv | medsiglip-448-v2 | 16 | 10 | 0.42 0.55 0.42 0.40 0.65 0.55 0.50 0.47 0.45 0.53 0.53 0.50 0.65 0.50 0.50 0.50 | 0.0 0.0 0.1 0.1 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.1 0.0 0.0 | 0.30 | 0.25:3 0.5:7 1:0 2:0 | 0.5751 | 0.5879 | 0.5760 | 107 |
| cv | rad-dino | 4 | 10 | 0.40 1.00 0.88 1.10 | 0.0 0.1 0.0 0.0 | 0.10 | 0.25:2 0.5:1 1:4 2:3 | 0.5260 | 0.5373 | 0.5298 | 26 |
| cv | rad-dino | 8 | 10 | 0.62 1.07 0.62 0.62 0.42 0.47 0.47 0.47 | 0.0 0.0 0.1 0.0 0.0 0.1 0.0 0.0 | 0.20 | 0.25:2 0.5:2 1:6 2:0 | 0.5398 | 0.5504 | 0.5433 | 54 |
| cv | rad-dino | 11 | 10 | 0.33 0.68 0.53 0.57 0.42 0.50 0.55 0.42 0.42 0.53 0.50 | 0.0 0.2 0.0 0.1 0.1 0.0 0.2 0.0 0.1 0.0 0.1 | 0.80 | 0.25:4 0.5:4 1:2 2:0 | 0.5493 | 0.5621 | 0.5509 | 80 |
| cv | rad-dino | 16 | 10 | 0.72 0.70 0.47 0.62 0.47 0.47 0.72 0.47 0.60 0.55 0.55 0.42 0.50 0.47 0.38 0.47 | 0.0 0.2 0.1 0.1 0.1 0.0 0.2 0.0 0.0 0.0 0.0 0.1 0.0 0.0 0.2 0.0 | 1.00 | 0.25:3 0.5:7 1:0 2:0 | 0.5530 | 0.5694 | 0.5534 | 111 |
| kta | medsiglip-448-v2 | 4 | 10 | 0.60 1.05 0.23 0.45 | 0.0 0.0 0.3 0.0 | 0.30 | 0.25:1 0.5:5 1:4 2:0 | 0.0586 | 0.0618 | 0.0589 | 27 |
| kta | medsiglip-448-v2 | 8 | 10 | 0.55 0.90 0.23 0.42 0.55 0.38 0.35 0.42 | 0.0 0.0 0.2 0.0 0.1 0.2 0.2 0.0 | 0.70 | 0.25:0 0.5:7 1:3 2:0 | 0.0625 | 0.0668 | 0.0629 | 59 |
| kta | medsiglip-448-v2 | 11 | 10 | 0.60 0.85 0.23 0.47 0.55 0.45 0.33 0.45 0.40 0.70 0.25 | 0.0 0.0 0.3 0.0 0.1 0.2 0.1 0.0 0.1 0.0 0.3 | 1.10 | 0.25:0 0.5:4 1:6 2:0 | 0.0666 | 0.0723 | 0.0672 | 85 |
| kta | medsiglip-448-v2 | 16 | 10 | 0.70 1.10 0.35 0.55 0.65 0.57 0.45 0.60 0.53 0.85 0.33 0.15 0.12 0.25 0.35 0.25 | 0.0 0.0 0.0 0.0 0.1 0.1 0.2 0.0 0.0 0.0 0.2 0.6 0.7 0.3 0.0 0.2 | 2.40 | 0.25:0 0.5:8 1:2 2:0 | 0.0628 | 0.0723 | 0.0631 | 125 |
| kta | rad-dino | 4 | 10 | 0.47 0.25 0.80 0.30 | 0.0 0.5 0.1 0.3 | 0.90 | 0.25:5 0.5:5 1:0 2:0 | 0.0614 | 0.0696 | 0.0617 | 27 |
| kta | rad-dino | 8 | 10 | 0.72 0.35 1.15 0.45 0.25 0.28 0.15 0.17 | 0.0 0.4 0.1 0.3 0.5 0.3 0.5 0.6 | 2.70 | 0.25:5 0.5:5 1:0 2:0 | 0.0554 | 0.0693 | 0.0556 | 61 |
| kta | rad-dino | 11 | 10 | 0.78 0.33 1.25 0.47 0.23 0.33 0.15 0.17 0.17 0.25 0.33 | 0.0 0.5 0.1 0.3 0.6 0.2 0.6 0.6 0.6 0.5 0.3 | 4.30 | 0.25:3 0.5:7 1:0 2:0 | 0.0528 | 0.0696 | 0.0529 | 87 |
| kta | rad-dino | 16 | 10 | 0.85 0.38 1.35 0.50 0.23 0.38 0.15 0.17 0.17 0.25 0.33 0.42 0.25 0.25 0.30 0.20 | 0.0 0.4 0.1 0.3 0.6 0.2 0.6 0.6 0.6 0.5 0.3 0.0 0.4 0.5 0.3 0.5 | 5.90 | 0.25:1 0.5:9 1:0 2:0 | 0.0500 | 0.0693 | 0.0500 | 126 |

## Issue 57: scale profiles, RBF control

| rule | encoder | q | n | mean value per feature (1 to q) | share of seeds switched off per feature | mean number switched off | global value chosen (value:seeds) | criterion start | criterion final | criterion global | evaluations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cv | medsiglip-448-v2 | 4 | 10 | 0.88 1.02 0.68 0.80 | 0.0 0.0 0.3 0.0 | 0.30 | 0.25:6 0.5:1 1:2 2:1 | 0.5058 | 0.5188 | 0.5153 | 27 |
| cv | medsiglip-448-v2 | 8 | 10 | 0.93 1.23 0.90 0.90 0.85 0.85 0.60 1.10 | 0.0 0.0 0.1 0.0 0.1 0.2 0.3 0.1 | 0.80 | 0.25:6 0.5:4 1:0 2:0 | 0.5311 | 0.5481 | 0.5423 | 55 |
| cv | medsiglip-448-v2 | 11 | 10 | 0.93 0.93 0.50 0.78 1.00 0.80 0.80 0.80 0.78 0.95 1.02 | 0.0 0.0 0.2 0.0 0.0 0.0 0.1 0.0 0.1 0.0 0.0 | 0.40 | 0.25:3 0.5:7 1:0 2:0 | 0.5636 | 0.5820 | 0.5743 | 85 |
| cv | medsiglip-448-v2 | 16 | 10 | 0.88 0.75 0.53 0.78 1.00 0.85 0.75 0.75 1.10 1.00 0.95 1.00 0.95 1.02 0.82 0.90 | 0.1 0.0 0.5 0.1 0.0 0.1 0.1 0.1 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.1 | 1.10 | 0.25:3 0.5:7 1:0 2:0 | 0.5612 | 0.5808 | 0.5759 | 102 |
| cv | rad-dino | 4 | 10 | 0.72 0.97 0.65 0.97 | 0.0 0.0 0.1 0.1 | 0.20 | 0.25:2 0.5:4 1:4 2:0 | 0.5261 | 0.5368 | 0.5308 | 27 |
| cv | rad-dino | 8 | 10 | 0.85 1.05 0.75 0.95 1.05 0.72 0.62 0.75 | 0.0 0.2 0.1 0.0 0.0 0.0 0.2 0.2 | 0.70 | 0.25:2 0.5:4 1:4 2:0 | 0.5334 | 0.5512 | 0.5427 | 56 |
| cv | rad-dino | 11 | 10 | 1.00 1.05 0.95 0.97 1.00 0.75 0.90 0.88 1.10 0.82 0.90 | 0.0 0.2 0.0 0.0 0.0 0.1 0.0 0.0 0.1 0.1 0.0 | 0.50 | 0.25:3 0.5:5 1:2 2:0 | 0.5422 | 0.5603 | 0.5517 | 82 |
| cv | rad-dino | 16 | 10 | 1.20 0.97 0.93 0.70 1.20 1.05 0.72 0.70 0.97 0.95 0.82 0.93 0.90 0.95 0.70 0.93 | 0.0 0.0 0.0 0.2 0.1 0.0 0.2 0.1 0.1 0.0 0.1 0.0 0.1 0.0 0.3 0.1 | 1.30 | 0.25:1 0.5:7 1:2 2:0 | 0.5461 | 0.5702 | 0.5544 | 121 |
| kta | medsiglip-448-v2 | 4 | 10 | 1.10 1.40 0.40 0.70 | 0.0 0.0 0.0 0.0 | 0.00 | 0.25:1 0.5:7 1:2 2:0 | 0.0551 | 0.0609 | 0.0571 | 28 |
| kta | medsiglip-448-v2 | 8 | 10 | 1.10 1.60 0.50 0.85 0.78 0.62 0.57 0.62 | 0.0 0.0 0.0 0.0 0.0 0.1 0.1 0.0 | 0.20 | 0.25:0 0.5:6 1:4 2:0 | 0.0596 | 0.0676 | 0.0601 | 62 |
| kta | medsiglip-448-v2 | 11 | 10 | 1.30 1.70 0.47 0.90 0.85 0.68 0.62 0.75 0.62 1.20 0.53 | 0.0 0.0 0.0 0.0 0.0 0.0 0.1 0.0 0.0 0.0 0.0 | 0.10 | 0.25:0 0.5:0 1:10 2:0 | 0.0656 | 0.0732 | 0.0656 | 85 |
| kta | medsiglip-448-v2 | 16 | 10 | 1.90 1.80 0.70 0.95 1.15 0.95 0.62 0.85 1.02 1.70 0.47 0.45 0.20 0.50 0.68 0.50 | 0.0 0.0 0.0 0.0 0.0 0.1 0.1 0.0 0.0 0.0 0.2 0.3 0.7 0.1 0.0 0.0 | 1.50 | 0.25:0 0.5:0 1:10 2:0 | 0.0599 | 0.0728 | 0.0599 | 126 |
| kta | rad-dino | 4 | 10 | 0.70 0.28 0.88 0.30 | 0.0 0.1 0.1 0.3 | 0.50 | 0.25:5 0.5:5 1:0 2:0 | 0.0527 | 0.0653 | 0.0599 | 31 |
| kta | rad-dino | 8 | 10 | 1.10 0.40 1.05 0.50 0.25 0.28 0.17 0.20 | 0.0 0.1 0.1 0.1 0.6 0.3 0.5 0.6 | 2.30 | 0.25:2 0.5:7 1:1 2:0 | 0.0465 | 0.0665 | 0.0499 | 65 |
| kta | rad-dino | 11 | 10 | 1.20 0.47 1.35 0.60 0.25 0.30 0.20 0.17 0.17 0.30 0.38 | 0.0 0.1 0.1 0.2 0.5 0.2 0.4 0.7 0.6 0.4 0.3 | 3.50 | 0.25:0 0.5:8 1:2 2:0 | 0.0447 | 0.0664 | 0.0467 | 89 |
| kta | rad-dino | 16 | 10 | 1.40 0.65 1.60 0.60 0.33 0.53 0.25 0.15 0.30 0.40 0.45 0.47 0.30 0.45 0.42 0.25 | 0.0 0.0 0.1 0.3 0.5 0.2 0.4 0.8 0.3 0.4 0.2 0.0 0.6 0.4 0.2 0.4 | 4.80 | 0.25:0 0.5:4 1:6 2:0 | 0.0433 | 0.0673 | 0.0436 | 129 |

## Issue 57: mean test F1

| encoder | q | q_b1 | q_b0.5 | q_g_cv | q_ard_cv | q_g_kta | q_ard_kta | rbf | rbf_g_cv | rbf_ard_cv | rbf_g_kta | rbf_ard_kta | lin | svm_linear_bal | svm_rbf_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.5063 | 0.5089 | 0.5022 | 0.4989 | 0.5024 | 0.4976 | 0.4978 | 0.4919 | 0.4973 | 0.4988 | 0.4905 | 0.5116 | 0.5116 | 0.5009 |
| medsiglip-448-v2 | 8 | 0.5223 | 0.5273 | 0.5232 | 0.5265 | 0.5272 | 0.5199 | 0.5272 | 0.5269 | 0.5100 | 0.5268 | 0.5296 | 0.5258 | 0.5258 | 0.5305 |
| medsiglip-448-v2 | 11 | 0.5488 | 0.5607 | 0.5587 | 0.5586 | 0.5520 | 0.5686 | 0.5529 | 0.5642 | 0.5488 | 0.5529 | 0.5504 | 0.5605 | 0.5605 | 0.5610 |
| medsiglip-448-v2 | 16 | 0.5465 | 0.5593 | 0.5625 | 0.5618 | 0.5634 | 0.5701 | 0.5552 | 0.5664 | 0.5561 | 0.5552 | 0.5596 | 0.5635 | 0.5635 | 0.5666 |
| rad-dino | 4 | 0.5221 | 0.5167 | 0.5246 | 0.5205 | 0.5142 | 0.5195 | 0.5330 | 0.5274 | 0.5199 | 0.5199 | 0.5173 | 0.5131 | 0.5131 | 0.5259 |
| rad-dino | 8 | 0.5390 | 0.5351 | 0.5412 | 0.5355 | 0.5335 | 0.5278 | 0.5362 | 0.5329 | 0.5285 | 0.5279 | 0.5213 | 0.5238 | 0.5238 | 0.5317 |
| rad-dino | 11 | 0.5447 | 0.5423 | 0.5391 | 0.5441 | 0.5385 | 0.5394 | 0.5430 | 0.5434 | 0.5394 | 0.5406 | 0.5335 | 0.5267 | 0.5267 | 0.5436 |
| rad-dino | 16 | 0.5565 | 0.5503 | 0.5456 | 0.5546 | 0.5512 | 0.5406 | 0.5581 | 0.5582 | 0.5507 | 0.5574 | 0.5389 | 0.5493 | 0.5493 | 0.5592 |

## Issue 57: mean test AUC

| encoder | q | q_b1 | q_b0.5 | q_g_cv | q_ard_cv | q_g_kta | q_ard_kta | rbf | rbf_g_cv | rbf_ard_cv | rbf_g_kta | rbf_ard_kta | lin | svm_linear_bal | svm_rbf_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.6646 | 0.6744 | 0.6743 | 0.6722 | 0.6683 | 0.6732 | 0.6605 | 0.6642 | 0.6653 | 0.6686 | 0.6704 | 0.6721 | 0.6721 | 0.6711 |
| medsiglip-448-v2 | 8 | 0.6968 | 0.7089 | 0.7057 | 0.7068 | 0.7041 | 0.7045 | 0.6927 | 0.7107 | 0.6911 | 0.7013 | 0.6951 | 0.7079 | 0.7079 | 0.7055 |
| medsiglip-448-v2 | 11 | 0.7294 | 0.7421 | 0.7387 | 0.7355 | 0.7327 | 0.7385 | 0.7300 | 0.7403 | 0.7269 | 0.7300 | 0.7289 | 0.7438 | 0.7438 | 0.7413 |
| medsiglip-448-v2 | 16 | 0.7289 | 0.7424 | 0.7448 | 0.7404 | 0.7415 | 0.7432 | 0.7320 | 0.7454 | 0.7272 | 0.7320 | 0.7294 | 0.7485 | 0.7485 | 0.7458 |
| rad-dino | 4 | 0.6899 | 0.6934 | 0.6857 | 0.6908 | 0.6935 | 0.6881 | 0.6885 | 0.6888 | 0.6821 | 0.6917 | 0.6857 | 0.6938 | 0.6938 | 0.6885 |
| rad-dino | 8 | 0.7089 | 0.7104 | 0.7068 | 0.7083 | 0.7087 | 0.7003 | 0.7052 | 0.7060 | 0.7030 | 0.7064 | 0.7004 | 0.7077 | 0.7077 | 0.7038 |
| rad-dino | 11 | 0.7120 | 0.7158 | 0.7120 | 0.7145 | 0.7136 | 0.7007 | 0.7148 | 0.7137 | 0.7099 | 0.7147 | 0.7014 | 0.7110 | 0.7110 | 0.7110 |
| rad-dino | 16 | 0.7243 | 0.7262 | 0.7217 | 0.7209 | 0.7261 | 0.7147 | 0.7276 | 0.7236 | 0.7174 | 0.7255 | 0.7134 | 0.7204 | 0.7204 | 0.7234 |

## Issue 57: geometry and concentration of the quantum kernels

| encoder | q | method | n | f1 | g_rbf_to_q | s_q | kta | offdiag_mean | eff_rank |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | q_b1 | 10 | 0.5063 | 1.356 | 1.3 | 0.0577 | 0.4457 | 6.7 |
| medsiglip-448-v2 | 4 | q_b0.5 | 10 | 0.5089 | 2.025 | 1.3 | 0.0586 | 0.7885 | 2.3 |
| medsiglip-448-v2 | 4 | q_g_cv | 10 | 0.5022 | 2.022 | 1.6 | 0.0582 | 0.7792 | 3.0 |
| medsiglip-448-v2 | 4 | q_ard_cv | 10 | 0.4989 | 2.082 | 1.6 | 0.0452 | 0.8084 | 2.2 |
| medsiglip-448-v2 | 4 | q_g_kta | 10 | 0.5024 | 1.790 | 1.4 | 0.0589 | 0.6653 | 4.0 |
| medsiglip-448-v2 | 4 | q_ard_kta | 10 | 0.4976 | 1.912 | 1.2 | 0.0618 | 0.7104 | 3.0 |
| medsiglip-448-v2 | 8 | q_b1 | 10 | 0.5223 | 1.175 | 2.7 | 0.0617 | 0.2681 | 27.7 |
| medsiglip-448-v2 | 8 | q_b0.5 | 10 | 0.5273 | 2.054 | 2.1 | 0.0625 | 0.6841 | 4.2 |
| medsiglip-448-v2 | 8 | q_g_cv | 10 | 0.5232 | 2.124 | 2.5 | 0.0621 | 0.7138 | 7.6 |
| medsiglip-448-v2 | 8 | q_ard_cv | 10 | 0.5265 | 2.126 | 2.3 | 0.0538 | 0.6173 | 5.4 |
| medsiglip-448-v2 | 8 | q_g_kta | 10 | 0.5272 | 1.792 | 2.3 | 0.0629 | 0.5590 | 11.3 |
| medsiglip-448-v2 | 8 | q_ard_kta | 10 | 0.5199 | 2.087 | 1.9 | 0.0668 | 0.6667 | 4.6 |
| medsiglip-448-v2 | 11 | q_b1 | 10 | 0.5488 | 1.104 | 4.1 | 0.0668 | 0.1886 | 69.8 |
| medsiglip-448-v2 | 11 | q_b0.5 | 10 | 0.5607 | 1.971 | 2.9 | 0.0666 | 0.6204 | 6.3 |
| medsiglip-448-v2 | 11 | q_g_cv | 10 | 0.5587 | 2.052 | 3.2 | 0.0664 | 0.6550 | 11.1 |
| medsiglip-448-v2 | 11 | q_ard_cv | 10 | 0.5586 | 1.961 | 3.1 | 0.0537 | 0.5435 | 8.3 |
| medsiglip-448-v2 | 11 | q_g_kta | 10 | 0.5520 | 1.462 | 3.6 | 0.0672 | 0.3615 | 43.5 |
| medsiglip-448-v2 | 11 | q_ard_kta | 10 | 0.5686 | 1.965 | 2.6 | 0.0723 | 0.5767 | 7.8 |
| medsiglip-448-v2 | 16 | q_b1 | 10 | 0.5465 | 0.973 | 6.0 | 0.0621 | 0.1030 | 255.7 |
| medsiglip-448-v2 | 16 | q_b0.5 | 10 | 0.5593 | 1.802 | 3.4 | 0.0628 | 0.5242 | 12.4 |
| medsiglip-448-v2 | 16 | q_g_cv | 10 | 0.5625 | 2.009 | 3.5 | 0.0621 | 0.6194 | 9.6 |
| medsiglip-448-v2 | 16 | q_ard_cv | 10 | 0.5618 | 1.903 | 3.7 | 0.0507 | 0.4978 | 15.8 |
| medsiglip-448-v2 | 16 | q_g_kta | 10 | 0.5634 | 1.641 | 3.9 | 0.0631 | 0.4394 | 59.5 |
| medsiglip-448-v2 | 16 | q_ard_kta | 10 | 0.5701 | 1.859 | 3.0 | 0.0723 | 0.4368 | 19.7 |
| rad-dino | 4 | q_b1 | 10 | 0.5221 | 1.412 | 1.4 | 0.0584 | 0.5639 | 4.8 |
| rad-dino | 4 | q_b0.5 | 10 | 0.5167 | 2.016 | 1.7 | 0.0614 | 0.8501 | 1.9 |
| rad-dino | 4 | q_g_cv | 10 | 0.5246 | 1.666 | 1.8 | 0.0536 | 0.5851 | 8.0 |
| rad-dino | 4 | q_ard_cv | 10 | 0.5205 | 1.794 | 1.9 | 0.0370 | 0.7196 | 3.0 |
| rad-dino | 4 | q_g_kta | 10 | 0.5142 | 2.165 | 1.9 | 0.0617 | 0.9104 | 1.5 |
| rad-dino | 4 | q_ard_kta | 10 | 0.5195 | 2.014 | 1.4 | 0.0696 | 0.8439 | 1.9 |
| rad-dino | 8 | q_b1 | 10 | 0.5390 | 1.206 | 2.5 | 0.0513 | 0.3768 | 17.1 |
| rad-dino | 8 | q_b0.5 | 10 | 0.5351 | 1.942 | 2.2 | 0.0554 | 0.7586 | 3.2 |
| rad-dino | 8 | q_g_cv | 10 | 0.5412 | 1.692 | 2.4 | 0.0531 | 0.5751 | 9.6 |
| rad-dino | 8 | q_ard_cv | 10 | 0.5355 | 2.074 | 2.5 | 0.0362 | 0.6410 | 4.6 |
| rad-dino | 8 | q_g_kta | 10 | 0.5335 | 2.171 | 2.4 | 0.0556 | 0.8472 | 2.3 |
| rad-dino | 8 | q_ard_kta | 10 | 0.5278 | 1.947 | 1.5 | 0.0693 | 0.6907 | 3.5 |
| rad-dino | 11 | q_b1 | 10 | 0.5447 | 1.155 | 3.5 | 0.0489 | 0.2806 | 41.0 |
| rad-dino | 11 | q_b0.5 | 10 | 0.5423 | 1.884 | 2.5 | 0.0528 | 0.6982 | 4.6 |
| rad-dino | 11 | q_g_cv | 10 | 0.5391 | 1.934 | 2.8 | 0.0517 | 0.6993 | 9.9 |
| rad-dino | 11 | q_ard_cv | 10 | 0.5441 | 1.974 | 2.9 | 0.0307 | 0.6575 | 5.1 |
| rad-dino | 11 | q_g_kta | 10 | 0.5385 | 2.053 | 2.6 | 0.0529 | 0.7630 | 3.7 |
| rad-dino | 11 | q_ard_kta | 10 | 0.5394 | 1.972 | 1.8 | 0.0696 | 0.6369 | 5.0 |
| rad-dino | 16 | q_b1 | 10 | 0.5565 | 1.095 | 5.0 | 0.0467 | 0.1806 | 125.5 |
| rad-dino | 16 | q_b0.5 | 10 | 0.5503 | 1.629 | 3.0 | 0.0500 | 0.6174 | 7.8 |
| rad-dino | 16 | q_g_cv | 10 | 0.5456 | 1.809 | 3.0 | 0.0499 | 0.6989 | 6.0 |
| rad-dino | 16 | q_ard_cv | 10 | 0.5546 | 1.940 | 3.2 | 0.0378 | 0.4853 | 11.8 |
| rad-dino | 16 | q_g_kta | 10 | 0.5512 | 1.686 | 3.0 | 0.0500 | 0.6427 | 7.3 |
| rad-dino | 16 | q_ard_kta | 10 | 0.5406 | 1.964 | 2.1 | 0.0693 | 0.5640 | 7.4 |

## Issue 57: paired comparison (test F1)

| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |
|---|---|---|---|---|---|---|---|
| q per-feature minus balanced rbf | rule cv | medsiglip-448-v2 | +0.0010 [-0.0130, +0.0137] tie | -0.0007 [-0.0096, +0.0079] tie | +0.0057 [-0.0055, +0.0181] tie | +0.0066 [-0.0006, +0.0145] tie | +0.0032 [-0.0030, +0.0088] tie |
| q per-feature minus balanced rbf | rule cv | rad-dino | -0.0125 [-0.0213, -0.0044] not separated | -0.0007 [-0.0095, +0.0075] tie | +0.0011 [-0.0189, +0.0226] not separated | -0.0034 [-0.0176, +0.0091] tie | -0.0039 [-0.0131, +0.0053] tie |
| q per-feature minus q global, same rule | rule cv | medsiglip-448-v2 | -0.0033 [-0.0129, +0.0056] tie | +0.0033 [-0.0033, +0.0107] tie | -0.0002 [-0.0093, +0.0087] tie | -0.0007 [-0.0082, +0.0074] tie | -0.0002 [-0.0049, +0.0054] tie |
| q per-feature minus q global, same rule | rule cv | rad-dino | -0.0041 [-0.0109, +0.0018] tie | -0.0057 [-0.0134, +0.0017] tie | +0.0050 [-0.0082, +0.0189] tie | +0.0090 [-0.0027, +0.0230] not separated | +0.0011 [-0.0048, +0.0063] tie |
| q per-feature minus q beta 1 | rule cv | medsiglip-448-v2 | -0.0074 [-0.0174, +0.0016] tie | +0.0042 [-0.0060, +0.0143] tie | +0.0098 [-0.0034, +0.0220] not separated | +0.0153 [+0.0031, +0.0307] not separated | +0.0055 [-0.0026, +0.0133] tie |
| q per-feature minus q beta 1 | rule cv | rad-dino | -0.0016 [-0.0121, +0.0084] tie | -0.0035 [-0.0123, +0.0055] tie | -0.0006 [-0.0176, +0.0168] tie | -0.0018 [-0.0156, +0.0122] tie | -0.0019 [-0.0115, +0.0074] tie |
| q per-feature minus rbf per-feature, same rule | rule cv | medsiglip-448-v2 | +0.0016 [-0.0136, +0.0146] tie | +0.0164 [+0.0009, +0.0360] not separated | +0.0098 [-0.0035, +0.0241] not separated | +0.0057 [-0.0042, +0.0146] tie | +0.0084 [+0.0034, +0.0128] ahead |
| q per-feature minus rbf per-feature, same rule | rule cv | rad-dino | +0.0006 [-0.0092, +0.0110] tie | +0.0070 [-0.0065, +0.0207] not separated | +0.0047 [-0.0095, +0.0181] tie | +0.0039 [-0.0060, +0.0133] tie | +0.0041 [-0.0013, +0.0096] tie |
| rbf per-feature minus balanced rbf | rule cv | medsiglip-448-v2 | -0.0005 [-0.0160, +0.0141] tie | -0.0171 [-0.0320, -0.0062] not separated | -0.0041 [-0.0227, +0.0140] not separated | +0.0009 [-0.0111, +0.0152] tie | -0.0052 [-0.0124, +0.0026] tie |
| rbf per-feature minus balanced rbf | rule cv | rad-dino | -0.0131 [-0.0255, -0.0026] not separated | -0.0077 [-0.0181, +0.0029] tie | -0.0036 [-0.0176, +0.0103] tie | -0.0074 [-0.0225, +0.0070] not separated | -0.0080 [-0.0158, -0.0010] tie |
| q per-feature minus svm_rbf_cv (bar) | rule cv | medsiglip-448-v2 | -0.0021 [-0.0100, +0.0054] tie | -0.0040 [-0.0154, +0.0088] tie | -0.0024 [-0.0085, +0.0041] tie | -0.0049 [-0.0138, +0.0037] tie | -0.0033 [-0.0082, +0.0031] tie |
| q per-feature minus svm_rbf_cv (bar) | rule cv | rad-dino | -0.0054 [-0.0160, +0.0033] tie | +0.0039 [-0.0080, +0.0156] tie | +0.0005 [-0.0137, +0.0168] tie | -0.0046 [-0.0155, +0.0069] tie | -0.0014 [-0.0093, +0.0066] tie |
| q per-feature minus svm_linear_bal (bar) | rule cv | medsiglip-448-v2 | -0.0127 [-0.0264, -0.0009] not separated | +0.0007 [-0.0097, +0.0118] tie | -0.0020 [-0.0150, +0.0115] tie | -0.0017 [-0.0133, +0.0114] tie | -0.0039 [-0.0101, +0.0009] tie |
| q per-feature minus svm_linear_bal (bar) | rule cv | rad-dino | +0.0074 [-0.0000, +0.0158] tie | +0.0117 [-0.0016, +0.0243] not separated | +0.0174 [+0.0048, +0.0309] not separated | +0.0054 [-0.0106, +0.0227] not separated | +0.0105 [+0.0010, +0.0200] tie |
| q global minus balanced rbf | rule cv | medsiglip-448-v2 | +0.0044 [-0.0083, +0.0163] tie | -0.0040 [-0.0159, +0.0072] tie | +0.0058 [-0.0072, +0.0191] tie | +0.0073 [-0.0042, +0.0193] tie | +0.0034 [-0.0027, +0.0097] tie |
| q global minus balanced rbf | rule cv | rad-dino | -0.0084 [-0.0186, +0.0014] tie | +0.0050 [-0.0019, +0.0126] tie | -0.0039 [-0.0285, +0.0235] not separated | -0.0125 [-0.0311, +0.0056] not separated | -0.0050 [-0.0134, +0.0050] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule cv | medsiglip-448-v2 | +0.0069 [-0.0009, +0.0137] tie | -0.0004 [-0.0076, +0.0069] tie | -0.0056 [-0.0129, +0.0006] tie | -0.0046 [-0.0129, +0.0032] tie | -0.0009 [-0.0040, +0.0033] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule cv | rad-dino | -0.0069 [-0.0176, +0.0026] tie | +0.0026 [-0.0052, +0.0095] tie | +0.0007 [-0.0155, +0.0163] tie | -0.0036 [-0.0153, +0.0095] tie | -0.0018 [-0.0095, +0.0048] tie |
| q global minus rbf global, same rule (post hoc) | rule cv | medsiglip-448-v2 | +0.0102 [-0.0019, +0.0237] not separated | -0.0037 [-0.0153, +0.0050] tie | -0.0055 [-0.0107, +0.0005] tie | -0.0039 [-0.0122, +0.0046] tie | -0.0007 [-0.0069, +0.0061] tie |
| q global minus rbf global, same rule (post hoc) | rule cv | rad-dino | -0.0028 [-0.0147, +0.0075] tie | +0.0083 [+0.0024, +0.0145] tie | -0.0043 [-0.0171, +0.0064] tie | -0.0126 [-0.0249, -0.0003] not separated | -0.0029 [-0.0068, +0.0014] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule cv | medsiglip-448-v2 | +0.0012 [-0.0086, +0.0115] tie | -0.0072 [-0.0158, +0.0006] tie | -0.0023 [-0.0102, +0.0060] tie | -0.0041 [-0.0138, +0.0042] tie | -0.0031 [-0.0076, +0.0017] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule cv | rad-dino | -0.0013 [-0.0130, +0.0093] tie | +0.0096 [-0.0007, +0.0195] tie | -0.0045 [-0.0158, +0.0062] tie | -0.0136 [-0.0254, -0.0023] not separated | -0.0025 [-0.0081, +0.0037] tie |
| q per-feature minus balanced rbf | rule kta | medsiglip-448-v2 | -0.0002 [-0.0134, +0.0132] tie | -0.0073 [-0.0196, +0.0047] tie | +0.0157 [+0.0030, +0.0288] not separated | +0.0149 [+0.0036, +0.0255] not separated | +0.0058 [-0.0027, +0.0130] tie |
| q per-feature minus balanced rbf | rule kta | rad-dino | -0.0135 [-0.0205, -0.0060] not separated | -0.0084 [-0.0159, -0.0009] tie | -0.0036 [-0.0253, +0.0187] not separated | -0.0175 [-0.0348, +0.0005] not separated | -0.0108 [-0.0208, -0.0010] not separated |
| q per-feature minus q global, same rule | rule kta | medsiglip-448-v2 | -0.0048 [-0.0122, +0.0028] tie | -0.0073 [-0.0170, +0.0010] tie | +0.0166 [+0.0002, +0.0304] not separated | +0.0067 [-0.0054, +0.0183] tie | +0.0028 [-0.0042, +0.0089] tie |
| q per-feature minus q global, same rule | rule kta | rad-dino | +0.0054 [-0.0092, +0.0213] not separated | -0.0056 [-0.0171, +0.0061] tie | +0.0009 [-0.0086, +0.0106] tie | -0.0106 [-0.0207, -0.0006] not separated | -0.0025 [-0.0102, +0.0052] tie |
| q per-feature minus q beta 1 | rule kta | medsiglip-448-v2 | -0.0087 [-0.0196, +0.0033] tie | -0.0024 [-0.0135, +0.0094] tie | +0.0198 [+0.0027, +0.0339] not separated | +0.0236 [+0.0106, +0.0376] not separated | +0.0081 [-0.0020, +0.0168] tie |
| q per-feature minus q beta 1 | rule kta | rad-dino | -0.0025 [-0.0116, +0.0088] tie | -0.0112 [-0.0224, -0.0008] not separated | -0.0053 [-0.0273, +0.0146] not separated | -0.0159 [-0.0352, -0.0002] not separated | -0.0087 [-0.0217, +0.0023] not separated |
| q per-feature minus rbf per-feature, same rule | rule kta | medsiglip-448-v2 | +0.0071 [-0.0052, +0.0196] tie | -0.0097 [-0.0206, +0.0006] not separated | +0.0182 [+0.0079, +0.0286] not separated | +0.0105 [+0.0008, +0.0198] tie | +0.0065 [-0.0006, +0.0129] tie |
| q per-feature minus rbf per-feature, same rule | rule kta | rad-dino | +0.0022 [-0.0079, +0.0145] tie | +0.0065 [-0.0023, +0.0142] tie | +0.0059 [-0.0036, +0.0153] tie | +0.0017 [-0.0097, +0.0128] tie | +0.0041 [-0.0016, +0.0110] tie |
| rbf per-feature minus balanced rbf | rule kta | medsiglip-448-v2 | -0.0073 [-0.0166, +0.0035] tie | +0.0024 [-0.0099, +0.0148] tie | -0.0025 [-0.0157, +0.0115] tie | +0.0044 [-0.0065, +0.0150] tie | -0.0007 [-0.0059, +0.0048] tie |
| rbf per-feature minus balanced rbf | rule kta | rad-dino | -0.0157 [-0.0257, -0.0052] not separated | -0.0149 [-0.0194, -0.0097] behind | -0.0095 [-0.0278, +0.0092] not separated | -0.0192 [-0.0408, +0.0016] not separated | -0.0148 [-0.0241, -0.0053] behind |
| q per-feature minus svm_rbf_cv (bar) | rule kta | medsiglip-448-v2 | -0.0033 [-0.0129, +0.0068] tie | -0.0105 [-0.0238, +0.0053] not separated | +0.0076 [+0.0000, +0.0153] tie | +0.0034 [-0.0053, +0.0111] tie | -0.0007 [-0.0062, +0.0056] tie |
| q per-feature minus svm_rbf_cv (bar) | rule kta | rad-dino | -0.0064 [-0.0148, +0.0018] tie | -0.0038 [-0.0182, +0.0099] tie | -0.0042 [-0.0129, +0.0047] tie | -0.0187 [-0.0275, -0.0105] behind | -0.0083 [-0.0161, -0.0011] tie |
| q per-feature minus svm_linear_bal (bar) | rule kta | medsiglip-448-v2 | -0.0140 [-0.0262, -0.0032] not separated | -0.0059 [-0.0152, +0.0055] tie | +0.0080 [-0.0008, +0.0164] tie | +0.0066 [-0.0052, +0.0179] tie | -0.0013 [-0.0063, +0.0045] tie |
| q per-feature minus svm_linear_bal (bar) | rule kta | rad-dino | +0.0065 [-0.0056, +0.0201] not separated | +0.0040 [-0.0149, +0.0206] not separated | +0.0127 [-0.0014, +0.0273] not separated | -0.0087 [-0.0207, +0.0027] not separated | +0.0036 [-0.0075, +0.0138] tie |
| q global minus balanced rbf | rule kta | medsiglip-448-v2 | +0.0046 [-0.0089, +0.0195] tie | +0.0001 [-0.0125, +0.0110] tie | -0.0009 [-0.0126, +0.0095] tie | +0.0082 [-0.0027, +0.0193] tie | +0.0030 [-0.0017, +0.0082] tie |
| q global minus balanced rbf | rule kta | rad-dino | -0.0189 [-0.0309, -0.0063] not separated | -0.0028 [-0.0095, +0.0039] tie | -0.0045 [-0.0271, +0.0202] not separated | -0.0069 [-0.0262, +0.0113] not separated | -0.0082 [-0.0193, +0.0030] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule kta | medsiglip-448-v2 | -0.0012 [-0.0079, +0.0063] tie | -0.0069 [-0.0186, +0.0038] tie | +0.0157 [+0.0030, +0.0288] not separated | +0.0149 [+0.0036, +0.0255] not separated | +0.0056 [-0.0001, +0.0109] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule kta | rad-dino | -0.0003 [-0.0101, +0.0128] tie | -0.0000 [-0.0136, +0.0136] tie | -0.0012 [-0.0131, +0.0130] tie | -0.0168 [-0.0346, +0.0015] not separated | -0.0046 [-0.0143, +0.0044] tie |
| q global minus rbf global, same rule (post hoc) | rule kta | medsiglip-448-v2 | +0.0036 [-0.0041, +0.0123] tie | +0.0004 [-0.0082, +0.0076] tie | -0.0009 [-0.0126, +0.0095] tie | +0.0082 [-0.0027, +0.0193] tie | +0.0028 [-0.0026, +0.0082] tie |
| q global minus rbf global, same rule (post hoc) | rule kta | rad-dino | -0.0057 [-0.0161, +0.0028] tie | +0.0056 [-0.0049, +0.0166] tie | -0.0020 [-0.0125, +0.0109] tie | -0.0062 [-0.0228, +0.0097] not separated | -0.0021 [-0.0098, +0.0048] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule kta | medsiglip-448-v2 | +0.0015 [-0.0097, +0.0127] tie | -0.0032 [-0.0141, +0.0092] tie | -0.0090 [-0.0208, +0.0030] not separated | -0.0032 [-0.0106, +0.0039] tie | -0.0035 [-0.0100, +0.0026] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule kta | rad-dino | -0.0118 [-0.0260, +0.0022] not separated | +0.0018 [-0.0099, +0.0131] tie | -0.0051 [-0.0193, +0.0064] tie | -0.0080 [-0.0216, +0.0042] not separated | -0.0058 [-0.0118, +0.0009] tie |
| q beta 1 minus balanced rbf | no rule | medsiglip-448-v2 | +0.0085 [-0.0024, +0.0220] not separated | -0.0049 [-0.0134, +0.0031] tie | -0.0041 [-0.0154, +0.0066] tie | -0.0087 [-0.0186, +0.0001] tie | -0.0023 [-0.0063, +0.0016] tie |
| q beta 1 minus balanced rbf | no rule | rad-dino | -0.0110 [-0.0187, -0.0021] tie | +0.0028 [-0.0056, +0.0116] tie | +0.0017 [-0.0078, +0.0104] tie | -0.0016 [-0.0162, +0.0147] tie | -0.0020 [-0.0080, +0.0044] tie |

## Issue 57: every row ahead or behind, any metric

| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rule cv | f1 | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | all q | +0.0084 | [+0.0034, +0.0128] | 9 / 1 | 0.0391 | ahead |
| rule kta | f1 | rbf per-feature minus balanced rbf | rad-dino | q8 | -0.0149 | [-0.0194, -0.0097] | 0 / 9 | 0.0312 | behind |
| rule kta | f1 | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0148 | [-0.0241, -0.0053] | 2 / 8 | 0.0469 | behind |
| rule kta | f1 | q per-feature minus svm_rbf_cv (bar) | rad-dino | q16 | -0.0187 | [-0.0275, -0.0105] | 1 / 9 | 0.0312 | behind |
| rule cv | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | all q | +0.0099 | [+0.0056, +0.0152] | 10 / 0 | 0.0039 | ahead |
| rule cv | auc | q per-feature minus q beta 1 | medsiglip-448-v2 | all q | +0.0088 | [+0.0047, +0.0135] | 9 / 1 | 0.0078 | ahead |
| rule cv | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | all q | +0.0111 | [+0.0056, +0.0165] | 9 / 1 | 0.0117 | ahead |
| rule cv | auc | q per-feature minus rbf per-feature, same rule | rad-dino | all q | +0.0055 | [+0.0011, +0.0108] | 8 / 2 | 0.0469 | ahead |
| rule cv | auc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0059 | [-0.0085, -0.0030] | 1 / 9 | 0.0156 | behind |
| rule cv | auc | q global minus balanced rbf | medsiglip-448-v2 | q8 | +0.0130 | [+0.0053, +0.0219] | 9 / 1 | 0.0312 | ahead |
| rule cv | auc | q global minus balanced rbf | medsiglip-448-v2 | q16 | +0.0127 | [+0.0060, +0.0207] | 9 / 1 | 0.0312 | ahead |
| rule cv | auc | q global minus balanced rbf | medsiglip-448-v2 | all q | +0.0121 | [+0.0073, +0.0182] | 10 / 0 | 0.0039 | ahead |
| rule kta | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | q4 | +0.0127 | [+0.0064, +0.0196] | 9 / 1 | 0.0469 | ahead |
| rule kta | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | all q | +0.0111 | [+0.0062, +0.0163] | 10 / 0 | 0.0039 | ahead |
| rule kta | auc | q per-feature minus q beta 1 | medsiglip-448-v2 | all q | +0.0099 | [+0.0043, +0.0157] | 9 / 1 | 0.0273 | ahead |
| rule kta | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | q11 | +0.0096 | [+0.0048, +0.0153] | 9 / 1 | 0.0410 | ahead |
| rule kta | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | q16 | +0.0138 | [+0.0085, +0.0194] | 9 / 1 | 0.0312 | ahead |
| rule kta | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | all q | +0.0089 | [+0.0047, +0.0132] | 9 / 1 | 0.0078 | ahead |
| rule kta | auc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0088 | [-0.0139, -0.0038] | 1 / 9 | 0.0234 | behind |
| rule kta | auc | q global minus balanced rbf | medsiglip-448-v2 | all q | +0.0079 | [+0.0051, +0.0108] | 9 / 1 | 0.0078 | ahead |
| no rule | auc | q beta 1 minus balanced rbf | medsiglip-448-v2 | q16 | -0.0032 | [-0.0046, -0.0018] | 0 / 10 | 0.0156 | behind |
| rule cv | acc | q per-feature minus svm_rbf_cv (bar) | medsiglip-448-v2 | all q | -0.0084 | [-0.0138, -0.0029] | 2 / 7 | 0.0469 | behind |
| rule cv | acc | q per-feature minus svm_linear_bal (bar) | medsiglip-448-v2 | q11 | -0.0189 | [-0.0299, -0.0097] | 0 / 9 | 0.0312 | behind |
| rule cv | acc | q per-feature minus svm_linear_bal (bar) | medsiglip-448-v2 | all q | -0.0103 | [-0.0177, -0.0043] | 1 / 8 | 0.0156 | behind |
| rule cv | acc | q per-feature minus rbf global, same rule (post hoc) | medsiglip-448-v2 | all q | -0.0084 | [-0.0136, -0.0026] | 1 / 9 | 0.0469 | behind |
| rule kta | acc | q per-feature minus balanced rbf | rad-dino | q8 | -0.0147 | [-0.0227, -0.0072] | 1 / 9 | 0.0312 | behind |
| rule kta | acc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0143 | [-0.0214, -0.0073] | 2 / 8 | 0.0156 | behind |
| rule kta | acc | q per-feature minus svm_rbf_cv (bar) | rad-dino | q16 | -0.0206 | [-0.0295, -0.0130] | 0 / 10 | 0.0156 | behind |
| rule kta | acc | q per-feature minus svm_rbf_cv (bar) | rad-dino | all q | -0.0120 | [-0.0199, -0.0047] | 2 / 8 | 0.0273 | behind |
| rule kta | acc | q per-feature minus svm_linear_bal (bar) | rad-dino | all q | -0.0112 | [-0.0202, -0.0039] | 1 / 9 | 0.0391 | behind |
