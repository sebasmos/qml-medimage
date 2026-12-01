# Summary tables (written by aggregate.py; aggregates only)

Paired cells read: mean difference [95 percent bootstrap interval] verdict. Verdict: ahead or behind = Holm-adjusted two-sided sign-flip p below 0.05 over the 8 cells of the contrast (the two "all q" cells are adjusted as their own family); tie = not ahead or behind and the interval inside plus or minus 0.02 F1; not separated = otherwise.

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
| i55 q beta 1 vs rerun_v2 qsvm_bal: largest absolute F1 difference of a cell mean | 1.11e-16 | <= 0.005 | True |
| i55 q beta 1 vs rerun_v2 qsvm_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i55 q beta 0.25 vs rerun_v2 qsvm_bal_b0.25: largest absolute F1 difference of a cell mean | 0.000279 | <= 0.005 | True |
| i55 q beta 0.25 vs rerun_v2 qsvm_bal_b0.25: runs compared / differing by more than 1e-9 / largest run difference | 80 / 1 / 0.0028 |  |  |
| i55 rbf vs rerun_v2 svm_rbf_bal: largest absolute F1 difference of a cell mean | 0.000348 | <= 0.005 | True |
| i55 rbf vs rerun_v2 svm_rbf_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 1 / 0.0035 |  |  |
| i55 lin (precomputed) vs rerun_v2 svm_linear_bal: largest absolute F1 difference of a cell mean | 0.000854 | <= 0.005 | True |
| i55 lin (precomputed) vs rerun_v2 svm_linear_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0085 |  |  |
| i55 svm_linear_bal vs rerun_v2 svm_linear_bal: largest absolute F1 difference of a cell mean | 0.000854 | <= 0.005 | True |
| i55 svm_linear_bal vs rerun_v2 svm_linear_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0085 |  |  |
| i55 svm_rbf_cv vs rerun_v2 svm_rbf_cv: largest absolute F1 difference of a cell mean | 0 | <= 0.005 | True |
| i55 svm_rbf_cv vs rerun_v2 svm_rbf_cv: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i56 pca q vs rerun_v2 qsvm_bal: largest absolute F1 difference of a cell mean | 1.11e-16 | <= 0.005 | True |
| i56 pca q vs rerun_v2 qsvm_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i56 pca rbf vs rerun_v2 svm_rbf_bal: largest absolute F1 difference of a cell mean | 0.000348 | <= 0.005 | True |
| i56 pca rbf vs rerun_v2 svm_rbf_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 1 / 0.0035 |  |  |
| i56 pca svm_rbf_cv vs rerun_v2 svm_rbf_cv: largest absolute F1 difference of a cell mean | 0 | <= 0.005 | True |
| i56 pca svm_rbf_cv vs rerun_v2 svm_rbf_cv: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i57 q_b1 vs rerun_v2 qsvm_bal: largest absolute F1 difference of a cell mean | 1.11e-16 | <= 0.005 | True |
| i57 q_b1 vs rerun_v2 qsvm_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i57 rbf vs rerun_v2 svm_rbf_bal: largest absolute F1 difference of a cell mean | 0 | <= 0.005 | True |
| i57 rbf vs rerun_v2 svm_rbf_bal: runs compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| i57 svm_rbf_cv vs rerun_v2 svm_rbf_cv: largest absolute F1 difference of a cell mean | 0.000312 | <= 0.005 | True |
| i57 svm_rbf_cv vs rerun_v2 svm_rbf_cv: runs compared / differing by more than 1e-9 / largest run difference | 80 / 2 / 0.0031 |  |  |
| quantum SVM at beta 1 computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0 | <= 0.005 | True |
| quantum SVM at beta 1 computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 0 / 0.0000 |  |  |
| balanced RBF computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000348 | <= 0.005 | True |
| balanced RBF computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 1 / 0.0035 |  |  |
| linear kernel computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000854 | <= 0.005 | True |
| linear kernel computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0085 |  |  |
| svm_linear_bal (bar) computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000854 | <= 0.005 | True |
| svm_linear_bal (bar) computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 3 / 0.0085 |  |  |
| svm_rbf_cv (bar) computed in each issue: largest absolute F1 difference of a cell mean between issues (amendment 2) | 0.000312 | <= 0.005 | True |
| svm_rbf_cv (bar) computed in each issue: units compared / differing by more than 1e-9 / largest run difference | 80 / 2 / 0.0031 |  |  |
| rule as first written, replaced by amendment 2: the bar identical across the issues, largest absolute F1 difference of a run | 0.00854 | <= 1e-9 | False |
| issue 57: largest absolute difference of the MPS and the statevector training Gram at the selected bandwidths | 1e-08 | <= 1e-7 | True |

## Issue 55: outcome by the rule of the runbook

- **beta 1: outcome O2, non-zero weight without a gain: the quantum kernel is used as a substitute, not as extra information.** Learned weight on K_Q: mean 0.15 over 80 runs (cell means 0.04 to 0.34; exactly 0 in 41 runs, 0.5 or more in 7); weights within 0.005 CV-F1 of the best span a quantum weight of 0.01 to 0.55 on average. Combined kernel minus the classical-only combination: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0045 to +0.0036 F1. Combined kernel minus the balanced RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0054 to +0.0064 F1. Combined kernel minus the CV-tuned RBF: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0054 to +0.0062 F1. Combined kernel minus the quantum kernel alone: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0029 to +0.0112 F1. Combined kernel minus the linear kernel alone: ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0086 to +0.0174 F1. Same rule on AUC: combined minus classical-only: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0024 to +0.0025 AUC; combined minus balanced RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0022 to +0.0136 AUC.
- **beta 0.25: outcome O2, non-zero weight without a gain: the quantum kernel is used as a substitute, not as extra information.** Learned weight on K_Q: mean 0.38 over 80 runs (cell means 0.25 to 0.57; exactly 0 in 11 runs, 0.5 or more in 27); weights within 0.005 CV-F1 of the best span a quantum weight of 0.03 to 0.85 on average. Combined kernel minus the classical-only combination: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0063 to +0.0051 F1. Combined kernel minus the balanced RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0069 to +0.0130 F1. Combined kernel minus the CV-tuned RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0125 to +0.0084 F1. Combined kernel minus the quantum kernel alone: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0127 to +0.0121 F1. Combined kernel minus the linear kernel alone: ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0122 to +0.0156 F1. Same rule on AUC: combined minus classical-only: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0010 to +0.0034 AUC; combined minus balanced RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0030 to +0.0118 AUC.

## Issue 55: learned weights (means over seeds)

| encoder | beta | q | n | a_mean | a_sd | b_mean | c_mean | n_a_zero | n_a_ge_half | share_q | share_rbf | share_lin | a_min_flat | a_max_flat | cv_gain_of_q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 1 | 4 | 10 | 0.14 | 0.20 | 0.07 | 0.79 | 5 | 1 | 0.18 | 0.07 | 0.75 | 0.01 | 0.69 | 0.0012 |
| medsiglip-448-v2 | 1 | 8 | 10 | 0.14 | 0.20 | 0.11 | 0.75 | 5 | 1 | 0.14 | 0.11 | 0.75 | 0.02 | 0.58 | 0.0014 |
| medsiglip-448-v2 | 1 | 11 | 10 | 0.15 | 0.19 | 0.12 | 0.73 | 5 | 1 | 0.13 | 0.10 | 0.77 | 0.03 | 0.51 | 0.0013 |
| medsiglip-448-v2 | 1 | 16 | 10 | 0.04 | 0.05 | 0.15 | 0.81 | 6 | 0 | 0.03 | 0.10 | 0.87 | 0.00 | 0.22 | 0.0006 |
| medsiglip-448-v2 | 0.25 | 4 | 10 | 0.57 | 0.40 | 0.16 | 0.27 | 0 | 5 | 0.60 | 0.17 | 0.23 | 0.10 | 0.85 | 0.0030 |
| medsiglip-448-v2 | 0.25 | 8 | 10 | 0.51 | 0.29 | 0.15 | 0.34 | 1 | 7 | 0.51 | 0.15 | 0.34 | 0.04 | 0.91 | 0.0021 |
| medsiglip-448-v2 | 0.25 | 11 | 10 | 0.26 | 0.16 | 0.23 | 0.51 | 0 | 1 | 0.23 | 0.21 | 0.56 | 0.01 | 0.83 | 0.0018 |
| medsiglip-448-v2 | 0.25 | 16 | 10 | 0.27 | 0.22 | 0.19 | 0.54 | 2 | 2 | 0.21 | 0.15 | 0.64 | 0.00 | 0.79 | 0.0010 |
| rad-dino | 1 | 4 | 10 | 0.19 | 0.30 | 0.24 | 0.57 | 5 | 1 | 0.21 | 0.29 | 0.50 | 0.00 | 0.76 | 0.0015 |
| rad-dino | 1 | 8 | 10 | 0.34 | 0.35 | 0.11 | 0.55 | 3 | 3 | 0.33 | 0.11 | 0.56 | 0.00 | 0.76 | 0.0020 |
| rad-dino | 1 | 11 | 10 | 0.09 | 0.14 | 0.27 | 0.64 | 6 | 0 | 0.08 | 0.25 | 0.67 | 0.00 | 0.52 | 0.0008 |
| rad-dino | 1 | 16 | 10 | 0.10 | 0.15 | 0.14 | 0.76 | 6 | 0 | 0.06 | 0.11 | 0.83 | 0.00 | 0.35 | 0.0011 |
| rad-dino | 0.25 | 4 | 10 | 0.25 | 0.31 | 0.31 | 0.44 | 5 | 2 | 0.28 | 0.36 | 0.36 | 0.00 | 0.88 | 0.0007 |
| rad-dino | 0.25 | 8 | 10 | 0.39 | 0.31 | 0.36 | 0.25 | 1 | 2 | 0.39 | 0.35 | 0.26 | 0.01 | 0.80 | 0.0015 |
| rad-dino | 0.25 | 11 | 10 | 0.36 | 0.22 | 0.31 | 0.33 | 0 | 3 | 0.34 | 0.30 | 0.36 | 0.05 | 0.88 | 0.0016 |
| rad-dino | 0.25 | 16 | 10 | 0.43 | 0.33 | 0.20 | 0.37 | 2 | 5 | 0.38 | 0.17 | 0.45 | 0.00 | 0.83 | 0.0018 |

## Issue 55: learned weights per seed (a/b/c in tenths: quantum/RBF/linear)

| encoder | beta | q | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 1 | 4 | 6/0/4 | 3/7/0 | 0/0/10 | 0/0/10 | 1/0/9 | 3/0/7 | 0/0/10 | 1/0/9 | 0/0/10 | 0/0/10 |
| medsiglip-448-v2 | 1 | 8 | 0/0/10 | 0/2/8 | 2/1/7 | 2/1/7 | 1/2/7 | 0/4/6 | 3/0/7 | 6/1/3 | 0/0/10 | 0/0/10 |
| medsiglip-448-v2 | 1 | 11 | 4/0/6 | 0/2/8 | 1/3/6 | 3/0/7 | 0/0/10 | 5/2/3 | 0/0/10 | 2/0/8 | 0/3/7 | 0/2/8 |
| medsiglip-448-v2 | 1 | 16 | 0/1/9 | 1/2/7 | 1/4/5 | 0/0/10 | 0/0/10 | 1/0/9 | 1/2/7 | 0/0/10 | 0/5/5 | 0/1/9 |
| medsiglip-448-v2 | 0.25 | 4 | 10/0/0 | 3/7/0 | 9/0/1 | 10/0/0 | 3/1/6 | 2/7/1 | 9/0/1 | 9/1/0 | 1/0/9 | 1/0/9 |
| medsiglip-448-v2 | 0.25 | 8 | 5/0/5 | 5/2/3 | 3/2/5 | 10/0/0 | 2/4/4 | 0/4/6 | 6/3/1 | 7/0/3 | 8/0/2 | 5/0/5 |
| medsiglip-448-v2 | 0.25 | 11 | 4/1/5 | 1/2/7 | 1/6/3 | 6/3/1 | 3/0/7 | 3/6/1 | 2/0/8 | 1/2/7 | 3/3/4 | 2/0/8 |
| medsiglip-448-v2 | 0.25 | 16 | 2/1/7 | 1/3/6 | 3/5/2 | 3/0/7 | 4/0/6 | 6/0/4 | 6/4/0 | 0/0/10 | 0/5/5 | 2/1/7 |
| rad-dino | 1 | 4 | 9/1/0 | 1/0/9 | 0/8/2 | 0/6/4 | 0/7/3 | 0/1/9 | 1/1/8 | 4/0/6 | 0/0/10 | 4/0/6 |
| rad-dino | 1 | 8 | 1/1/8 | 7/0/3 | 0/4/6 | 9/1/0 | 8/2/0 | 3/0/7 | 0/3/7 | 2/0/8 | 0/0/10 | 4/0/6 |
| rad-dino | 1 | 11 | 0/3/7 | 0/1/9 | 2/8/0 | 4/0/6 | 2/0/8 | 0/1/9 | 0/2/8 | 1/9/0 | 0/0/10 | 0/3/7 |
| rad-dino | 1 | 16 | 0/2/8 | 0/0/10 | 3/1/6 | 0/0/10 | 2/0/8 | 0/9/1 | 0/2/8 | 1/0/9 | 0/0/10 | 4/0/6 |
| rad-dino | 0.25 | 4 | 8/1/1 | 4/0/6 | 0/8/2 | 0/6/4 | 0/7/3 | 7/1/2 | 4/5/1 | 0/1/9 | 0/0/10 | 2/2/6 |
| rad-dino | 0.25 | 8 | 4/1/5 | 8/2/0 | 4/4/2 | 1/4/5 | 4/6/0 | 4/2/4 | 1/3/6 | 3/7/0 | 10/0/0 | 0/7/3 |
| rad-dino | 0.25 | 11 | 2/3/5 | 8/1/1 | 1/9/0 | 6/4/0 | 4/3/3 | 2/1/7 | 4/2/4 | 5/5/0 | 2/0/8 | 2/3/5 |
| rad-dino | 0.25 | 16 | 3/2/5 | 1/0/9 | 0/5/5 | 7/0/3 | 6/1/3 | 5/5/0 | 9/1/0 | 8/2/0 | 0/0/10 | 4/4/2 |

## Issue 55: mean test F1 and kernel geometry

| encoder | beta | q | quantum | rbf | lin | mkl2 | mkl3 | svm_linear_bal | svm_rbf_cv | g_rbf_to_q | g_rbf_to_mkl3 | s_q | s_rbf | s_lin | s_mkl3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 1 | 4 | 0.5059 | 0.4979 | 0.5119 | 0.5032 | 0.5033 | 0.5119 | 0.4990 | 1.357 | 1.853 | 1.3 | 2.0 | 0.5 | 1.1 |
| medsiglip-448-v2 | 1 | 8 | 0.5225 | 0.5274 | 0.5258 | 0.5295 | 0.5263 | 0.5258 | 0.5299 | 1.176 | 1.618 | 2.7 | 3.2 | 1.3 | 2.1 |
| medsiglip-448-v2 | 1 | 11 | 0.5493 | 0.5534 | 0.5597 | 0.5613 | 0.5588 | 0.5597 | 0.5613 | 1.106 | 1.550 | 4.1 | 4.2 | 1.9 | 2.9 |
| medsiglip-448-v2 | 1 | 16 | 0.5496 | 0.5544 | 0.5643 | 0.5601 | 0.5609 | 0.5643 | 0.5662 | 0.977 | 1.525 | 5.9 | 5.0 | 2.4 | 3.2 |
| medsiglip-448-v2 | 0.25 | 4 | 0.5078 | 0.4979 | 0.5119 | 0.5032 | 0.4997 | 0.5119 | 0.4990 | 2.334 | 1.975 | 1.8 | 2.0 | 0.5 | 1.5 |
| medsiglip-448-v2 | 0.25 | 8 | 0.5234 | 0.5274 | 0.5258 | 0.5295 | 0.5289 | 0.5258 | 0.5299 | 2.535 | 1.906 | 2.7 | 3.2 | 1.3 | 2.1 |
| medsiglip-448-v2 | 0.25 | 11 | 0.5593 | 0.5534 | 0.5597 | 0.5613 | 0.5664 | 0.5597 | 0.5613 | 2.544 | 1.578 | 3.4 | 4.2 | 1.9 | 2.6 |
| medsiglip-448-v2 | 0.25 | 16 | 0.5665 | 0.5544 | 0.5643 | 0.5601 | 0.5538 | 0.5643 | 0.5662 | 2.508 | 1.591 | 3.6 | 5.0 | 2.4 | 3.0 |
| rad-dino | 1 | 4 | 0.5218 | 0.5330 | 0.5131 | 0.5320 | 0.5276 | 0.5131 | 0.5293 | 1.416 | 1.575 | 1.4 | 2.0 | 0.7 | 1.5 |
| rad-dino | 1 | 8 | 0.5387 | 0.5347 | 0.5238 | 0.5322 | 0.5358 | 0.5238 | 0.5297 | 1.206 | 1.517 | 2.5 | 3.0 | 1.2 | 2.2 |
| rad-dino | 1 | 11 | 0.5445 | 0.5431 | 0.5267 | 0.5448 | 0.5441 | 0.5267 | 0.5441 | 1.156 | 1.501 | 3.5 | 3.7 | 1.6 | 2.6 |
| rad-dino | 1 | 16 | 0.5571 | 0.5577 | 0.5503 | 0.5620 | 0.5612 | 0.5503 | 0.5550 | 1.095 | 1.544 | 4.9 | 4.2 | 2.1 | 2.6 |
| rad-dino | 0.25 | 4 | 0.5147 | 0.5330 | 0.5131 | 0.5320 | 0.5261 | 0.5131 | 0.5293 | 2.288 | 1.690 | 2.2 | 2.0 | 0.7 | 1.6 |
| rad-dino | 0.25 | 8 | 0.5290 | 0.5347 | 0.5238 | 0.5322 | 0.5365 | 0.5238 | 0.5297 | 2.388 | 1.780 | 2.6 | 3.0 | 1.2 | 2.3 |
| rad-dino | 0.25 | 11 | 0.5317 | 0.5431 | 0.5267 | 0.5448 | 0.5423 | 0.5267 | 0.5441 | 2.435 | 1.686 | 2.8 | 3.7 | 1.6 | 2.5 |
| rad-dino | 0.25 | 16 | 0.5514 | 0.5577 | 0.5503 | 0.5620 | 0.5634 | 0.5503 | 0.5550 | 2.265 | 1.751 | 3.0 | 4.2 | 2.1 | 2.8 |

## Issue 55: paired comparison (test F1)

| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |
|---|---|---|---|---|---|---|---|
| mkl3 minus mkl2 (classical only) | beta 1 | medsiglip-448-v2 | +0.0001 [-0.0052, +0.0055] tie | -0.0031 [-0.0053, -0.0011] tie | -0.0025 [-0.0081, +0.0014] tie | +0.0008 [-0.0013, +0.0037] tie | -0.0012 [-0.0036, +0.0009] tie |
| mkl3 minus mkl2 (classical only) | beta 1 | rad-dino | -0.0045 [-0.0101, -0.0006] tie | +0.0036 [-0.0029, +0.0114] tie | -0.0007 [-0.0041, +0.0021] tie | -0.0008 [-0.0082, +0.0071] tie | -0.0006 [-0.0028, +0.0018] tie |
| mkl3 minus rbf | beta 1 | medsiglip-448-v2 | +0.0054 [-0.0070, +0.0174] tie | -0.0011 [-0.0087, +0.0066] tie | +0.0054 [-0.0071, +0.0180] tie | +0.0064 [-0.0103, +0.0219] not separated | +0.0040 [-0.0032, +0.0110] tie |
| mkl3 minus rbf | beta 1 | rad-dino | -0.0054 [-0.0124, +0.0015] tie | +0.0011 [-0.0090, +0.0111] tie | +0.0010 [-0.0124, +0.0171] tie | +0.0035 [-0.0111, +0.0182] tie | +0.0000 [-0.0057, +0.0064] tie |
| mkl3 minus q | beta 1 | medsiglip-448-v2 | -0.0027 [-0.0104, +0.0054] tie | +0.0038 [-0.0072, +0.0142] tie | +0.0095 [+0.0012, +0.0175] tie | +0.0112 [-0.0063, +0.0302] not separated | +0.0055 [-0.0030, +0.0141] tie |
| mkl3 minus q | beta 1 | rad-dino | +0.0058 [-0.0018, +0.0135] tie | -0.0029 [-0.0116, +0.0048] tie | -0.0003 [-0.0154, +0.0141] tie | +0.0041 [-0.0102, +0.0173] tie | +0.0017 [-0.0072, +0.0093] tie |
| mkl3 minus lin | beta 1 | medsiglip-448-v2 | -0.0086 [-0.0205, +0.0017] not separated | +0.0005 [-0.0095, +0.0109] tie | -0.0009 [-0.0121, +0.0107] tie | -0.0035 [-0.0134, +0.0057] tie | -0.0031 [-0.0097, +0.0023] tie |
| mkl3 minus lin | beta 1 | rad-dino | +0.0145 [+0.0049, +0.0247] not separated | +0.0120 [-0.0008, +0.0237] not separated | +0.0174 [+0.0043, +0.0317] not separated | +0.0109 [-0.0038, +0.0283] not separated | +0.0137 [+0.0054, +0.0220] ahead |
| mkl3 minus svm_rbf_cv (bar) | beta 1 | medsiglip-448-v2 | +0.0043 [-0.0037, +0.0123] tie | -0.0036 [-0.0131, +0.0090] tie | -0.0025 [-0.0098, +0.0043] tie | -0.0054 [-0.0157, +0.0045] tie | -0.0018 [-0.0058, +0.0036] tie |
| mkl3 minus svm_rbf_cv (bar) | beta 1 | rad-dino | -0.0017 [-0.0100, +0.0070] tie | +0.0061 [-0.0011, +0.0146] tie | -0.0000 [-0.0101, +0.0105] tie | +0.0062 [-0.0066, +0.0194] tie | +0.0026 [-0.0030, +0.0085] tie |
| mkl3 minus svm_linear_bal (bar) | beta 1 | medsiglip-448-v2 | -0.0086 [-0.0205, +0.0017] not separated | +0.0005 [-0.0095, +0.0109] tie | -0.0009 [-0.0121, +0.0107] tie | -0.0035 [-0.0134, +0.0057] tie | -0.0031 [-0.0097, +0.0023] tie |
| mkl3 minus svm_linear_bal (bar) | beta 1 | rad-dino | +0.0145 [+0.0049, +0.0247] not separated | +0.0120 [-0.0008, +0.0237] not separated | +0.0174 [+0.0043, +0.0317] not separated | +0.0109 [-0.0038, +0.0283] not separated | +0.0137 [+0.0054, +0.0220] ahead |
| q minus rbf | beta 1 | medsiglip-448-v2 | +0.0080 [-0.0039, +0.0218] not separated | -0.0049 [-0.0134, +0.0031] tie | -0.0041 [-0.0161, +0.0075] tie | -0.0048 [-0.0148, +0.0024] tie | -0.0015 [-0.0059, +0.0028] tie |
| q minus rbf | beta 1 | rad-dino | -0.0113 [-0.0189, -0.0024] tie | +0.0040 [-0.0047, +0.0134] tie | +0.0013 [-0.0090, +0.0111] tie | -0.0006 [-0.0150, +0.0160] tie | -0.0016 [-0.0080, +0.0051] tie |
| mkl2 minus rbf | beta 1 | medsiglip-448-v2 | +0.0053 [-0.0052, +0.0161] tie | +0.0020 [-0.0053, +0.0092] tie | +0.0079 [-0.0057, +0.0229] not separated | +0.0057 [-0.0101, +0.0195] tie | +0.0052 [-0.0022, +0.0127] tie |
| mkl2 minus rbf | beta 1 | rad-dino | -0.0010 [-0.0089, +0.0062] tie | -0.0026 [-0.0110, +0.0059] tie | +0.0016 [-0.0123, +0.0181] tie | +0.0043 [-0.0111, +0.0203] not separated | +0.0006 [-0.0054, +0.0072] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 1 | medsiglip-448-v2 | +0.0069 [-0.0004, +0.0147] tie | -0.0073 [-0.0189, +0.0046] tie | -0.0120 [-0.0235, -0.0009] not separated | -0.0166 [-0.0325, -0.0024] not separated | -0.0073 [-0.0164, +0.0011] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 1 | rad-dino | -0.0076 [-0.0174, +0.0024] tie | +0.0090 [-0.0003, +0.0180] tie | +0.0003 [-0.0170, +0.0208] not separated | +0.0021 [-0.0150, +0.0215] not separated | +0.0010 [-0.0089, +0.0130] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 1 | medsiglip-448-v2 | -0.0059 [-0.0171, +0.0054] tie | -0.0033 [-0.0180, +0.0108] tie | -0.0104 [-0.0265, +0.0062] not separated | -0.0147 [-0.0314, +0.0014] not separated | -0.0086 [-0.0168, +0.0003] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 1 | rad-dino | +0.0087 [-0.0010, +0.0219] not separated | +0.0149 [+0.0001, +0.0274] not separated | +0.0177 [-0.0061, +0.0429] not separated | +0.0068 [-0.0160, +0.0352] not separated | +0.0120 [-0.0022, +0.0281] not separated |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 1 | medsiglip-448-v2 | +0.0042 [-0.0042, +0.0126] tie | -0.0004 [-0.0097, +0.0115] tie | -0.0000 [-0.0054, +0.0052] tie | -0.0061 [-0.0159, +0.0035] tie | -0.0006 [-0.0041, +0.0036] tie |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 1 | rad-dino | +0.0027 [-0.0039, +0.0094] tie | +0.0025 [-0.0093, +0.0139] tie | +0.0006 [-0.0077, +0.0101] tie | +0.0070 [-0.0015, +0.0162] tie | +0.0032 [-0.0018, +0.0084] tie |
| mkl2 minus lin (post hoc) | beta 1 | medsiglip-448-v2 | -0.0087 [-0.0202, +0.0029] not separated | +0.0037 [-0.0076, +0.0153] tie | +0.0016 [-0.0077, +0.0119] tie | -0.0042 [-0.0134, +0.0046] tie | -0.0019 [-0.0089, +0.0036] tie |
| mkl2 minus lin (post hoc) | beta 1 | rad-dino | +0.0190 [+0.0081, +0.0312] not separated | +0.0083 [-0.0066, +0.0200] not separated | +0.0181 [+0.0061, +0.0317] not separated | +0.0117 [-0.0008, +0.0283] not separated | +0.0143 [+0.0065, +0.0227] ahead |
| mkl3 minus mkl2 (classical only) | beta 0.25 | medsiglip-448-v2 | -0.0035 [-0.0137, +0.0055] tie | -0.0006 [-0.0048, +0.0031] tie | +0.0051 [+0.0011, +0.0097] tie | -0.0063 [-0.0122, -0.0016] tie | -0.0013 [-0.0046, +0.0020] tie |
| mkl3 minus mkl2 (classical only) | beta 0.25 | rad-dino | -0.0059 [-0.0163, +0.0015] tie | +0.0043 [+0.0003, +0.0088] tie | -0.0025 [-0.0056, +0.0001] tie | +0.0014 [-0.0046, +0.0071] tie | -0.0007 [-0.0042, +0.0023] tie |
| mkl3 minus rbf | beta 0.25 | medsiglip-448-v2 | +0.0018 [-0.0120, +0.0153] tie | +0.0014 [-0.0078, +0.0096] tie | +0.0130 [+0.0008, +0.0264] not separated | -0.0007 [-0.0145, +0.0118] tie | +0.0039 [-0.0035, +0.0112] tie |
| mkl3 minus rbf | beta 0.25 | rad-dino | -0.0069 [-0.0152, +0.0006] tie | +0.0017 [-0.0052, +0.0086] tie | -0.0009 [-0.0147, +0.0158] tie | +0.0057 [-0.0123, +0.0230] not separated | -0.0001 [-0.0086, +0.0085] tie |
| mkl3 minus q | beta 0.25 | medsiglip-448-v2 | -0.0081 [-0.0176, +0.0004] tie | +0.0054 [-0.0034, +0.0151] tie | +0.0070 [-0.0007, +0.0156] tie | -0.0127 [-0.0185, -0.0067] tie | -0.0021 [-0.0073, +0.0027] tie |
| mkl3 minus q | beta 0.25 | rad-dino | +0.0114 [-0.0013, +0.0244] not separated | +0.0075 [-0.0011, +0.0173] tie | +0.0106 [-0.0024, +0.0231] not separated | +0.0121 [+0.0029, +0.0222] not separated | +0.0104 [+0.0037, +0.0168] ahead |
| mkl3 minus lin | beta 0.25 | medsiglip-448-v2 | -0.0122 [-0.0225, -0.0017] not separated | +0.0031 [-0.0085, +0.0157] tie | +0.0067 [-0.0030, +0.0175] tie | -0.0106 [-0.0183, -0.0036] tie | -0.0033 [-0.0090, +0.0018] tie |
| mkl3 minus lin | beta 0.25 | rad-dino | +0.0131 [+0.0045, +0.0227] not separated | +0.0126 [-0.0000, +0.0239] not separated | +0.0156 [+0.0021, +0.0300] not separated | +0.0131 [+0.0034, +0.0274] not separated | +0.0136 [+0.0075, +0.0204] ahead |
| mkl3 minus svm_rbf_cv (bar) | beta 0.25 | medsiglip-448-v2 | +0.0007 [-0.0083, +0.0093] tie | -0.0010 [-0.0104, +0.0112] tie | +0.0050 [+0.0003, +0.0098] tie | -0.0125 [-0.0215, -0.0031] not separated | -0.0019 [-0.0060, +0.0027] tie |
| mkl3 minus svm_rbf_cv (bar) | beta 0.25 | rad-dino | -0.0032 [-0.0147, +0.0063] tie | +0.0068 [-0.0048, +0.0173] tie | -0.0019 [-0.0113, +0.0079] tie | +0.0084 [-0.0002, +0.0175] tie | +0.0025 [-0.0031, +0.0080] tie |
| mkl3 minus svm_linear_bal (bar) | beta 0.25 | medsiglip-448-v2 | -0.0122 [-0.0225, -0.0017] not separated | +0.0031 [-0.0085, +0.0157] tie | +0.0067 [-0.0030, +0.0175] tie | -0.0106 [-0.0183, -0.0036] tie | -0.0033 [-0.0090, +0.0018] tie |
| mkl3 minus svm_linear_bal (bar) | beta 0.25 | rad-dino | +0.0131 [+0.0045, +0.0227] not separated | +0.0126 [-0.0000, +0.0239] not separated | +0.0156 [+0.0021, +0.0300] not separated | +0.0131 [+0.0034, +0.0274] not separated | +0.0136 [+0.0075, +0.0204] ahead |
| q minus rbf | beta 0.25 | medsiglip-448-v2 | +0.0099 [-0.0059, +0.0244] not separated | -0.0040 [-0.0163, +0.0078] tie | +0.0060 [-0.0100, +0.0237] not separated | +0.0120 [+0.0015, +0.0220] not separated | +0.0060 [-0.0016, +0.0133] tie |
| q minus rbf | beta 0.25 | rad-dino | -0.0183 [-0.0302, -0.0056] not separated | -0.0057 [-0.0134, +0.0016] tie | -0.0114 [-0.0343, +0.0159] not separated | -0.0063 [-0.0283, +0.0157] not separated | -0.0105 [-0.0220, +0.0027] not separated |
| mkl2 minus rbf | beta 0.25 | medsiglip-448-v2 | +0.0053 [-0.0052, +0.0161] tie | +0.0020 [-0.0053, +0.0092] tie | +0.0079 [-0.0057, +0.0229] not separated | +0.0057 [-0.0101, +0.0195] tie | +0.0052 [-0.0022, +0.0127] tie |
| mkl2 minus rbf | beta 0.25 | rad-dino | -0.0010 [-0.0089, +0.0062] tie | -0.0026 [-0.0110, +0.0059] tie | +0.0016 [-0.0123, +0.0181] tie | +0.0043 [-0.0111, +0.0203] not separated | +0.0006 [-0.0054, +0.0072] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | medsiglip-448-v2 | +0.0088 [-0.0052, +0.0248] not separated | -0.0065 [-0.0174, +0.0088] tie | -0.0020 [-0.0094, +0.0045] tie | +0.0002 [-0.0068, +0.0083] tie | +0.0002 [-0.0067, +0.0071] tie |
| q minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | rad-dino | -0.0146 [-0.0288, +0.0003] not separated | -0.0007 [-0.0115, +0.0100] tie | -0.0124 [-0.0253, +0.0002] not separated | -0.0037 [-0.0115, +0.0045] tie | -0.0078 [-0.0141, -0.0004] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 0.25 | medsiglip-448-v2 | -0.0041 [-0.0141, +0.0044] tie | -0.0024 [-0.0076, +0.0027] tie | -0.0004 [-0.0079, +0.0073] tie | +0.0021 [-0.0048, +0.0097] tie | -0.0012 [-0.0056, +0.0036] tie |
| q minus svm_linear_bal (bar) (post hoc) | beta 0.25 | rad-dino | +0.0016 [-0.0044, +0.0081] tie | +0.0052 [-0.0059, +0.0161] tie | +0.0050 [-0.0018, +0.0123] tie | +0.0011 [-0.0059, +0.0085] tie | +0.0032 [-0.0033, +0.0101] tie |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | medsiglip-448-v2 | +0.0042 [-0.0042, +0.0126] tie | -0.0004 [-0.0097, +0.0115] tie | -0.0000 [-0.0054, +0.0052] tie | -0.0061 [-0.0159, +0.0035] tie | -0.0006 [-0.0041, +0.0036] tie |
| mkl2 minus svm_rbf_cv (bar) (post hoc) | beta 0.25 | rad-dino | +0.0027 [-0.0039, +0.0094] tie | +0.0025 [-0.0093, +0.0139] tie | +0.0006 [-0.0077, +0.0101] tie | +0.0070 [-0.0015, +0.0162] tie | +0.0032 [-0.0018, +0.0084] tie |
| mkl2 minus lin (post hoc) | beta 0.25 | medsiglip-448-v2 | -0.0087 [-0.0202, +0.0029] not separated | +0.0037 [-0.0076, +0.0153] tie | +0.0016 [-0.0077, +0.0119] tie | -0.0042 [-0.0134, +0.0046] tie | -0.0019 [-0.0089, +0.0036] tie |
| mkl2 minus lin (post hoc) | beta 0.25 | rad-dino | +0.0190 [+0.0081, +0.0312] not separated | +0.0083 [-0.0066, +0.0200] not separated | +0.0181 [+0.0061, +0.0317] not separated | +0.0117 [-0.0008, +0.0283] not separated | +0.0143 [+0.0065, +0.0227] ahead |

## Issue 55: every row ahead or behind, any metric

| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| beta 1 | f1 | mkl3 minus lin | rad-dino | all q | +0.0137 | [+0.0054, +0.0220] | 8 / 1 | 0.0391 | ahead |
| beta 1 | f1 | mkl3 minus svm_linear_bal (bar) | rad-dino | all q | +0.0137 | [+0.0054, +0.0220] | 8 / 1 | 0.0391 | ahead |
| beta 1 | f1 | mkl2 minus lin (post hoc) | rad-dino | all q | +0.0143 | [+0.0065, +0.0227] | 8 / 1 | 0.0234 | ahead |
| beta 1 | auc | mkl3 minus rbf | medsiglip-448-v2 | all q | +0.0109 | [+0.0070, +0.0153] | 10 / 0 | 0.0039 | ahead |
| beta 1 | auc | mkl3 minus q | medsiglip-448-v2 | q16 | +0.0155 | [+0.0088, +0.0223] | 9 / 1 | 0.0469 | ahead |
| beta 1 | auc | mkl3 minus q | medsiglip-448-v2 | all q | +0.0097 | [+0.0054, +0.0142] | 9 / 1 | 0.0117 | ahead |
| beta 1 | auc | mkl3 minus svm_rbf_cv (bar) | rad-dino | all q | +0.0037 | [+0.0016, +0.0061] | 8 / 1 | 0.0156 | ahead |
| beta 1 | auc | q minus rbf | medsiglip-448-v2 | q16 | -0.0034 | [-0.0048, -0.0020] | 0 / 10 | 0.0156 | behind |
| beta 1 | auc | mkl2 minus rbf | medsiglip-448-v2 | all q | +0.0104 | [+0.0059, +0.0154] | 10 / 0 | 0.0039 | ahead |
| beta 1 | auc | q minus svm_rbf_cv (bar) (post hoc) | medsiglip-448-v2 | q16 | -0.0168 | [-0.0238, -0.0099] | 0 / 10 | 0.0156 | behind |
| beta 1 | auc | q minus svm_rbf_cv (bar) (post hoc) | medsiglip-448-v2 | all q | -0.0103 | [-0.0172, -0.0036] | 1 / 9 | 0.0391 | behind |
| beta 1 | auc | q minus svm_linear_bal (bar) (post hoc) | medsiglip-448-v2 | q16 | -0.0193 | [-0.0264, -0.0122] | 1 / 9 | 0.0312 | behind |
| beta 1 | auc | q minus svm_linear_bal (bar) (post hoc) | medsiglip-448-v2 | all q | -0.0130 | [-0.0213, -0.0037] | 1 / 9 | 0.0430 | behind |
| beta 0.25 | f1 | mkl3 minus q | rad-dino | all q | +0.0104 | [+0.0037, +0.0168] | 8 / 2 | 0.0430 | ahead |
| beta 0.25 | f1 | mkl3 minus lin | rad-dino | all q | +0.0136 | [+0.0075, +0.0204] | 9 / 1 | 0.0078 | ahead |
| beta 0.25 | f1 | mkl3 minus svm_linear_bal (bar) | rad-dino | all q | +0.0136 | [+0.0075, +0.0204] | 9 / 1 | 0.0078 | ahead |
| beta 0.25 | f1 | mkl2 minus lin (post hoc) | rad-dino | all q | +0.0143 | [+0.0065, +0.0227] | 8 / 1 | 0.0234 | ahead |
| beta 0.25 | auc | mkl3 minus rbf | medsiglip-448-v2 | all q | +0.0112 | [+0.0055, +0.0179] | 10 / 0 | 0.0039 | ahead |
| beta 0.25 | auc | mkl3 minus lin | medsiglip-448-v2 | q16 | -0.0044 | [-0.0077, -0.0015] | 0 / 9 | 0.0312 | behind |
| beta 0.25 | auc | mkl3 minus svm_linear_bal (bar) | medsiglip-448-v2 | q16 | -0.0044 | [-0.0077, -0.0015] | 0 / 9 | 0.0312 | behind |
| beta 0.25 | auc | q minus rbf | medsiglip-448-v2 | all q | +0.0142 | [+0.0067, +0.0221] | 9 / 1 | 0.0156 | ahead |
| beta 0.25 | auc | mkl2 minus rbf | medsiglip-448-v2 | all q | +0.0104 | [+0.0059, +0.0154] | 10 / 0 | 0.0039 | ahead |
| beta 0.25 | acc | mkl3 minus q | medsiglip-448-v2 | q16 | -0.0080 | [-0.0118, -0.0046] | 0 / 9 | 0.0312 | behind |
| beta 0.25 | acc | mkl3 minus q | medsiglip-448-v2 | all q | -0.0075 | [-0.0124, -0.0027] | 1 / 9 | 0.0273 | behind |
| beta 0.25 | acc | q minus rbf | medsiglip-448-v2 | q11 | +0.0193 | [+0.0076, +0.0328] | 9 / 1 | 0.0469 | ahead |
| beta 0.25 | acc | q minus rbf | medsiglip-448-v2 | all q | +0.0102 | [+0.0039, +0.0165] | 8 / 2 | 0.0391 | ahead |

## Issue 56: outcome by the rule of the runbook

- **pls: outcome O1, the quantum kernel is not ahead of the RBF on the same projected features in any cell.** Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0051 to +0.0116 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0196 to +0.0028 F1. Quantum minus linear on the same features: ahead in 1, behind in 0, tie in 7, not separated in 0 of 8 cells; cell means -0.0027 to +0.0180 F1 (ahead: rad-dino q11). Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0620 to +0.0776 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). Quantum minus the balanced linear SVM on PCA features (bar): ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0572 to +0.0651 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 1, behind in 0, tie in 7, not separated in 0 of 8 cells; cell means -0.0014 to +0.0123 AUC (ahead: rad-dino q4); quantum minus nested CV-tuned RBF: ahead in 0, behind in 8, tie in 0, not separated in 0 of 8 cells; cell means -0.0352 to -0.0051 AUC (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, medsiglip-448-v2 q4, medsiglip-448-v2 q8, rad-dino q11, rad-dino q16, rad-dino q4, rad-dino q8). Quantum kernel, pls minus PCA: ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0641 to +0.0707 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). RBF, pls minus PCA: ahead in 1, behind in 0, tie in 0, not separated in 7 of 8 cells; cell means -0.0660 to +0.0749 F1 (ahead: medsiglip-448-v2 q4). Linear, pls minus PCA: ahead in 1, behind in 1, tie in 0, not separated in 6 of 8 cells; cell means -0.0637 to +0.0653 F1 (ahead: medsiglip-448-v2 q4) (behind: rad-dino q16). Change of the quantum kernel minus change of the RBF: ahead in 1, behind in 0, tie in 3, not separated in 4 of 8 cells; cell means -0.0090 to +0.0197 F1 (ahead: rad-dino q4).
- **lda: outcome O1, the quantum kernel is not ahead of the RBF on the same projected features in any cell.** Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0094 to +0.0062 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 6, tie in 0, not separated in 2 of 8 cells; cell means -0.0363 to -0.0158 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, rad-dino q11, rad-dino q16, rad-dino q4, rad-dino q8). Quantum minus linear on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0016 to +0.0083 F1. Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 0, behind in 3, tie in 0, not separated in 5 of 8 cells; cell means -0.0581 to +0.0175 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, rad-dino q16). Quantum minus the balanced linear SVM on PCA features (bar): ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0562 to +0.0108 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16). Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 0, behind in 2, tie in 6, not separated in 0 of 8 cells; cell means -0.0055 to +0.0088 AUC (behind: rad-dino q11, rad-dino q16); quantum minus nested CV-tuned RBF: ahead in 0, behind in 8, tie in 0, not separated in 0 of 8 cells; cell means -0.0510 to -0.0124 AUC (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, medsiglip-448-v2 q4, medsiglip-448-v2 q8, rad-dino q11, rad-dino q16, rad-dino q4, rad-dino q8). Quantum kernel, lda minus PCA: ahead in 0, behind in 1, tie in 0, not separated in 7 of 8 cells; cell means -0.0414 to +0.0105 F1 (behind: medsiglip-448-v2 q11). RBF, lda minus PCA: ahead in 0, behind in 0, tie in 0, not separated in 8 of 8 cells; cell means -0.0466 to +0.0189 F1. Linear, lda minus PCA: ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0578 to +0.0095 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16). Change of the quantum kernel minus change of the RBF: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0084 to +0.0117 F1.
- pls_perm (null arm, projection fitted on permuted training labels): Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0060 to +0.0125 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0181 to +0.0284 F1. Quantum minus linear on the same features: ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0196 to +0.0092 F1. Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 0, behind in 3, tie in 0, not separated in 5 of 8 cells; cell means -0.0479 to -0.0015 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16, rad-dino q4). Quantum minus the balanced linear SVM on PCA features (bar): ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0336 to -0.0089 F1 (behind: medsiglip-448-v2 q11, medsiglip-448-v2 q16). Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0045 to +0.0100 AUC; quantum minus nested CV-tuned RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0165 to +0.0055 AUC. Quantum kernel, pls_perm minus PCA: ahead in 0, behind in 2, tie in 0, not separated in 6 of 8 cells; cell means -0.0403 to -0.0075 F1 (behind: rad-dino q4, rad-dino q8). RBF, pls_perm minus PCA: ahead in 0, behind in 1, tie in 0, not separated in 7 of 8 cells; cell means -0.0641 to +0.0007 F1 (behind: rad-dino q4). Linear, pls_perm minus PCA: ahead in 0, behind in 0, tie in 1, not separated in 7 of 8 cells; cell means -0.0361 to -0.0043 F1. Change of the quantum kernel minus change of the RBF: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0091 to +0.0238 F1.
- pca (control, the preprocessing of the issues): Quantum minus balanced RBF on the same features: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0113 to +0.0080 F1. Quantum minus nested CV-tuned RBF on the same features: ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0155 to +0.0084 F1. Quantum minus linear on the same features: ahead in 0, behind in 0, tie in 2, not separated in 6 of 8 cells; cell means -0.0147 to +0.0177 F1. Quantum minus the CV-tuned RBF on PCA features (bar): ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0166 to +0.0090 F1. Quantum minus the balanced linear SVM on PCA features (bar): ahead in 0, behind in 0, tie in 2, not separated in 6 of 8 cells; cell means -0.0147 to +0.0177 F1. Same rule on AUC: quantum minus balanced RBF on the same features: ahead in 0, behind in 1, tie in 7, not separated in 0 of 8 cells; cell means -0.0034 to +0.0044 AUC (behind: medsiglip-448-v2 q16); quantum minus nested CV-tuned RBF: ahead in 0, behind in 1, tie in 7, not separated in 0 of 8 cells; cell means -0.0153 to +0.0041 AUC (behind: medsiglip-448-v2 q16).

## Issue 56: PCA, PLS, LDA tables, MedSigLIP

| q | projection | f1_q | f1_rbf | f1_lin | f1_rbf_cvn | f1_svm_linear_bal | f1_svm_rbf_cv | auc_q | auc_rbf | auc_lin | g_rbf_to_q | g_lin_to_q | s_q | s_rbf | s_lin | kta_q | kta_rbf | train_minus_test_f1_q | train_minus_test_f1_rbf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | pca | 0.5059 | 0.4979 | 0.5116 | 0.5064 | 0.5116 | 0.4990 | 0.6648 | 0.6605 | 0.6722 | 1.357 | 5.569 | 1.3 | 2.0 | 0.5 | 0.0577 | 0.0552 | 0.013 | 0.035 |
| 4 | pls | 0.5766 | 0.5728 | 0.5769 | 0.5785 |  |  | 0.7501 | 0.7465 | 0.7532 | 1.433 | 6.148 | 2.0 | 2.8 | 0.6 | 0.1278 | 0.1129 | 0.042 | 0.054 |
| 4 | lda | 0.5165 | 0.5168 | 0.5126 | 0.5322 |  |  | 0.6813 | 0.6750 | 0.6869 | 1.393 | 5.947 | 4.2 | 5.8 | 2.2 | 0.2744 | 0.1991 | 0.252 | 0.257 |
| 4 | pls_perm | 0.4975 | 0.4986 | 0.5033 | 0.4990 |  |  | 0.6702 | 0.6603 | 0.6720 | 1.522 | 6.089 | 1.4 | 2.1 | 0.3 | 0.0438 | 0.0466 | 0.021 | 0.038 |
| 8 | pca | 0.5225 | 0.5274 | 0.5258 | 0.5258 | 0.5258 | 0.5299 | 0.6973 | 0.6928 | 0.7079 | 1.176 | 3.692 | 2.7 | 3.2 | 1.3 | 0.0619 | 0.0598 | 0.063 | 0.078 |
| 8 | pls | 0.5619 | 0.5503 | 0.5569 | 0.5591 |  |  | 0.7243 | 0.7224 | 0.7271 | 1.237 | 4.473 | 4.1 | 4.9 | 1.6 | 0.1260 | 0.1148 | 0.109 | 0.135 |
| 8 | lda | 0.5151 | 0.5116 | 0.5100 | 0.5414 |  |  | 0.6809 | 0.6806 | 0.6826 | 1.176 | 3.976 | 6.0 | 7.6 | 3.3 | 0.2236 | 0.1674 | 0.269 | 0.279 |
| 8 | pls_perm | 0.5150 | 0.5210 | 0.5215 | 0.5148 |  |  | 0.6890 | 0.6845 | 0.6934 | 1.279 | 4.341 | 2.6 | 3.3 | 0.9 | 0.0453 | 0.0474 | 0.056 | 0.079 |
| 11 | pca | 0.5493 | 0.5534 | 0.5597 | 0.5581 | 0.5597 | 0.5613 | 0.7292 | 0.7299 | 0.7439 | 1.106 | 2.932 | 4.1 | 4.2 | 1.9 | 0.0669 | 0.0657 | 0.101 | 0.102 |
| 11 | pls | 0.5458 | 0.5367 | 0.5484 | 0.5479 |  |  | 0.7072 | 0.7057 | 0.7092 | 1.148 | 3.604 | 5.6 | 6.1 | 2.5 | 0.1230 | 0.1144 | 0.166 | 0.188 |
| 11 | lda | 0.5129 | 0.5067 | 0.5046 | 0.5427 |  |  | 0.6752 | 0.6781 | 0.6755 | 1.053 | 3.186 | 7.6 | 8.3 | 4.0 | 0.1991 | 0.1588 | 0.288 | 0.296 |
| 11 | pls_perm | 0.5261 | 0.5251 | 0.5374 | 0.5329 |  |  | 0.6994 | 0.6998 | 0.7159 | 1.128 | 3.434 | 3.7 | 4.1 | 1.4 | 0.0490 | 0.0505 | 0.102 | 0.119 |
| 16 | pca | 0.5496 | 0.5544 | 0.5643 | 0.5651 | 0.5643 | 0.5662 | 0.7292 | 0.7325 | 0.7485 | 0.977 | 2.098 | 5.9 | 5.0 | 2.4 | 0.0622 | 0.0600 | 0.175 | 0.139 |
| 16 | pls | 0.5296 | 0.5267 | 0.5271 | 0.5415 |  |  | 0.7008 | 0.7006 | 0.6985 | 1.030 | 2.567 | 8.3 | 7.9 | 3.8 | 0.1183 | 0.1141 | 0.261 | 0.250 |
| 16 | lda | 0.5082 | 0.5176 | 0.5066 | 0.5445 |  |  | 0.6826 | 0.6857 | 0.6747 | 0.922 | 2.239 | 9.9 | 9.1 | 5.1 | 0.1677 | 0.1450 | 0.333 | 0.307 |
| 16 | pls_perm | 0.5382 | 0.5367 | 0.5578 | 0.5563 |  |  | 0.7145 | 0.7190 | 0.7304 | 1.000 | 2.470 | 5.6 | 5.1 | 2.2 | 0.0508 | 0.0512 | 0.179 | 0.159 |

## Issue 56: PCA, PLS, LDA tables, RAD-DINO

| q | projection | f1_q | f1_rbf | f1_lin | f1_rbf_cvn | f1_svm_linear_bal | f1_svm_rbf_cv | auc_q | auc_rbf | auc_lin | g_rbf_to_q | g_lin_to_q | s_q | s_rbf | s_lin | kta_q | kta_rbf | train_minus_test_f1_q | train_minus_test_f1_rbf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | pca | 0.5218 | 0.5330 | 0.5131 | 0.5268 | 0.5131 | 0.5293 | 0.6900 | 0.6884 | 0.6939 | 1.416 | 4.570 | 1.4 | 2.0 | 0.7 | 0.0585 | 0.0527 | 0.015 | 0.016 |
| 4 | pls | 0.5280 | 0.5195 | 0.5181 | 0.5358 |  |  | 0.7068 | 0.6945 | 0.7106 | 1.595 | 6.457 | 4.2 | 4.9 | 1.6 | 0.2462 | 0.2027 | 0.208 | 0.226 |
| 4 | lda | 0.5239 | 0.5235 | 0.5225 | 0.5451 |  |  | 0.7170 | 0.7082 | 0.7201 | 1.390 | 4.710 | 3.4 | 4.8 | 2.1 | 0.3301 | 0.2387 | 0.230 | 0.234 |
| 4 | pls_perm | 0.4814 | 0.4690 | 0.4769 | 0.4531 |  |  | 0.6417 | 0.6347 | 0.6466 | 1.654 | 6.376 | 1.2 | 2.0 | 0.2 | 0.0276 | 0.0286 | 0.006 | 0.042 |
| 8 | pca | 0.5387 | 0.5347 | 0.5238 | 0.5336 | 0.5238 | 0.5297 | 0.7089 | 0.7049 | 0.7077 | 1.206 | 3.053 | 2.5 | 3.0 | 1.2 | 0.0515 | 0.0467 | 0.037 | 0.055 |
| 8 | pls | 0.5043 | 0.5093 | 0.4999 | 0.5181 |  |  | 0.6807 | 0.6785 | 0.6835 | 1.326 | 4.703 | 6.7 | 7.8 | 3.2 | 0.2251 | 0.1899 | 0.297 | 0.306 |
| 8 | lda | 0.5190 | 0.5199 | 0.5169 | 0.5454 |  |  | 0.7128 | 0.7113 | 0.7153 | 1.209 | 3.476 | 4.9 | 6.6 | 3.4 | 0.2706 | 0.1945 | 0.248 | 0.254 |
| 8 | pls_perm | 0.5023 | 0.4977 | 0.4954 | 0.4978 |  |  | 0.6650 | 0.6630 | 0.6616 | 1.354 | 4.307 | 2.1 | 2.9 | 0.7 | 0.0269 | 0.0280 | 0.037 | 0.080 |
| 11 | pca | 0.5445 | 0.5431 | 0.5267 | 0.5420 | 0.5267 | 0.5441 | 0.7118 | 0.7148 | 0.7109 | 1.156 | 2.502 | 3.5 | 3.7 | 1.6 | 0.0490 | 0.0448 | 0.065 | 0.072 |
| 11 | pls | 0.4995 | 0.4985 | 0.4815 | 0.5190 |  |  | 0.6668 | 0.6669 | 0.6703 | 1.164 | 3.645 | 8.2 | 9.1 | 4.3 | 0.2071 | 0.1765 | 0.326 | 0.340 |
| 11 | lda | 0.5182 | 0.5238 | 0.5198 | 0.5474 |  |  | 0.7121 | 0.7147 | 0.7148 | 1.117 | 2.524 | 6.0 | 7.3 | 4.3 | 0.2411 | 0.1787 | 0.265 | 0.260 |
| 11 | pls_perm | 0.5178 | 0.5221 | 0.5087 | 0.5193 |  |  | 0.6840 | 0.6822 | 0.6811 | 1.172 | 3.420 | 3.1 | 3.6 | 1.2 | 0.0294 | 0.0305 | 0.070 | 0.095 |
| 16 | pca | 0.5571 | 0.5577 | 0.5503 | 0.5487 | 0.5503 | 0.5550 | 0.7243 | 0.7277 | 0.7204 | 1.095 | 1.684 | 4.9 | 4.2 | 2.1 | 0.0468 | 0.0433 | 0.117 | 0.084 |
| 16 | pls | 0.4931 | 0.4918 | 0.4866 | 0.5005 |  |  | 0.6609 | 0.6623 | 0.6660 | 1.056 | 2.590 | 10.5 | 10.6 | 5.9 | 0.1778 | 0.1546 | 0.374 | 0.373 |
| 16 | lda | 0.5196 | 0.5250 | 0.5182 | 0.5368 |  |  | 0.7105 | 0.7160 | 0.7140 | 1.044 | 1.712 | 7.8 | 8.0 | 5.3 | 0.2109 | 0.1647 | 0.292 | 0.269 |
| 16 | pls_perm | 0.5349 | 0.5388 | 0.5337 | 0.5402 |  |  | 0.7033 | 0.7048 | 0.7039 | 1.020 | 2.393 | 4.7 | 4.4 | 1.8 | 0.0322 | 0.0332 | 0.143 | 0.127 |

## Issue 56: paired comparison (test F1)

| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |
|---|---|---|---|---|---|---|---|
| q minus rbf, same features | pca | medsiglip-448-v2 | +0.0080 [-0.0039, +0.0218] not separated | -0.0049 [-0.0134, +0.0031] tie | -0.0041 [-0.0161, +0.0075] tie | -0.0048 [-0.0148, +0.0024] tie | -0.0015 [-0.0059, +0.0028] tie |
| q minus rbf, same features | pca | rad-dino | -0.0113 [-0.0189, -0.0024] tie | +0.0040 [-0.0047, +0.0134] tie | +0.0013 [-0.0090, +0.0111] tie | -0.0006 [-0.0150, +0.0160] tie | -0.0016 [-0.0080, +0.0051] tie |
| q minus lin, same features | pca | medsiglip-448-v2 | -0.0056 [-0.0169, +0.0057] tie | -0.0033 [-0.0180, +0.0108] tie | -0.0104 [-0.0265, +0.0062] not separated | -0.0147 [-0.0314, +0.0014] not separated | -0.0085 [-0.0167, +0.0004] tie |
| q minus lin, same features | pca | rad-dino | +0.0087 [-0.0010, +0.0219] not separated | +0.0149 [+0.0001, +0.0274] not separated | +0.0177 [-0.0061, +0.0429] not separated | +0.0068 [-0.0160, +0.0352] not separated | +0.0120 [-0.0022, +0.0281] not separated |
| q minus nested CV-tuned rbf, same features | pca | medsiglip-448-v2 | -0.0005 [-0.0088, +0.0082] tie | -0.0033 [-0.0122, +0.0067] tie | -0.0089 [-0.0215, +0.0030] not separated | -0.0155 [-0.0326, -0.0012] not separated | -0.0070 [-0.0145, -0.0002] tie |
| q minus nested CV-tuned rbf, same features | pca | rad-dino | -0.0051 [-0.0131, +0.0026] tie | +0.0051 [-0.0045, +0.0146] tie | +0.0025 [-0.0161, +0.0219] not separated | +0.0084 [-0.0106, +0.0290] not separated | +0.0027 [-0.0067, +0.0134] tie |
| q minus svm_rbf_cv on PCA (bar) | pca | medsiglip-448-v2 | +0.0069 [-0.0004, +0.0147] tie | -0.0073 [-0.0189, +0.0046] tie | -0.0120 [-0.0235, -0.0009] not separated | -0.0166 [-0.0325, -0.0024] not separated | -0.0073 [-0.0164, +0.0011] tie |
| q minus svm_rbf_cv on PCA (bar) | pca | rad-dino | -0.0076 [-0.0174, +0.0024] tie | +0.0090 [-0.0003, +0.0180] tie | +0.0003 [-0.0170, +0.0208] not separated | +0.0021 [-0.0150, +0.0215] not separated | +0.0010 [-0.0089, +0.0130] tie |
| q minus svm_linear_bal on PCA (bar) | pca | medsiglip-448-v2 | -0.0056 [-0.0169, +0.0057] tie | -0.0033 [-0.0180, +0.0108] tie | -0.0104 [-0.0265, +0.0062] not separated | -0.0147 [-0.0314, +0.0014] not separated | -0.0085 [-0.0167, +0.0004] tie |
| q minus svm_linear_bal on PCA (bar) | pca | rad-dino | +0.0087 [-0.0010, +0.0219] not separated | +0.0149 [+0.0001, +0.0274] not separated | +0.0177 [-0.0061, +0.0429] not separated | +0.0068 [-0.0160, +0.0352] not separated | +0.0120 [-0.0022, +0.0281] not separated |
| q minus rbf, same features | pls | medsiglip-448-v2 | +0.0039 [-0.0043, +0.0118] tie | +0.0116 [+0.0042, +0.0185] tie | +0.0090 [+0.0024, +0.0155] tie | +0.0029 [-0.0032, +0.0098] tie | +0.0069 [+0.0038, +0.0096] ahead |
| q minus rbf, same features | pls | rad-dino | +0.0084 [+0.0029, +0.0138] tie | -0.0051 [-0.0128, +0.0032] tie | +0.0010 [-0.0049, +0.0066] tie | +0.0013 [-0.0080, +0.0109] tie | +0.0014 [-0.0027, +0.0056] tie |
| q minus lin, same features | pls | medsiglip-448-v2 | -0.0003 [-0.0112, +0.0097] tie | +0.0050 [-0.0035, +0.0146] tie | -0.0027 [-0.0186, +0.0138] tie | +0.0025 [-0.0128, +0.0182] tie | +0.0012 [-0.0075, +0.0090] tie |
| q minus lin, same features | pls | rad-dino | +0.0098 [+0.0055, +0.0144] tie | +0.0044 [-0.0037, +0.0119] tie | +0.0180 [+0.0126, +0.0247] ahead | +0.0065 [-0.0017, +0.0144] tie | +0.0097 [+0.0063, +0.0133] ahead |
| q minus nested CV-tuned rbf, same features | pls | medsiglip-448-v2 | -0.0018 [-0.0104, +0.0070] tie | +0.0028 [-0.0096, +0.0139] tie | -0.0021 [-0.0131, +0.0097] tie | -0.0119 [-0.0294, +0.0034] not separated | -0.0033 [-0.0088, +0.0028] tie |
| q minus nested CV-tuned rbf, same features | pls | rad-dino | -0.0078 [-0.0189, +0.0040] tie | -0.0138 [-0.0290, +0.0016] not separated | -0.0196 [-0.0353, -0.0045] not separated | -0.0075 [-0.0184, +0.0026] tie | -0.0122 [-0.0222, -0.0032] not separated |
| q minus svm_rbf_cv on PCA (bar) | pls | medsiglip-448-v2 | +0.0776 [+0.0576, +0.0965] ahead | +0.0320 [+0.0095, +0.0532] not separated | -0.0156 [-0.0387, +0.0074] not separated | -0.0366 [-0.0640, -0.0119] not separated | +0.0144 [+0.0006, +0.0296] not separated |
| q minus svm_rbf_cv on PCA (bar) | pls | rad-dino | -0.0014 [-0.0246, +0.0192] not separated | -0.0254 [-0.0478, +0.0014] not separated | -0.0447 [-0.0685, -0.0198] not separated | -0.0620 [-0.0763, -0.0464] behind | -0.0334 [-0.0507, -0.0138] behind |
| q minus svm_linear_bal on PCA (bar) | pls | medsiglip-448-v2 | +0.0651 [+0.0495, +0.0818] ahead | +0.0361 [+0.0117, +0.0614] not separated | -0.0139 [-0.0366, +0.0083] not separated | -0.0347 [-0.0657, -0.0061] not separated | +0.0131 [-0.0048, +0.0319] not separated |
| q minus svm_linear_bal on PCA (bar) | pls | rad-dino | +0.0149 [-0.0117, +0.0394] not separated | -0.0195 [-0.0450, +0.0091] not separated | -0.0272 [-0.0469, -0.0052] not separated | -0.0572 [-0.0773, -0.0363] behind | -0.0223 [-0.0424, -0.0006] not separated |
| q: projection minus PCA | pls | medsiglip-448-v2 | +0.0707 [+0.0527, +0.0868] ahead | +0.0394 [+0.0150, +0.0633] not separated | -0.0035 [-0.0286, +0.0226] not separated | -0.0200 [-0.0518, +0.0087] not separated | +0.0216 [+0.0055, +0.0402] not separated |
| q: projection minus PCA | pls | rad-dino | +0.0062 [-0.0197, +0.0295] not separated | -0.0344 [-0.0554, -0.0109] not separated | -0.0450 [-0.0730, -0.0134] not separated | -0.0641 [-0.0872, -0.0391] behind | -0.0343 [-0.0555, -0.0106] not separated |
| rbf: projection minus PCA | pls | medsiglip-448-v2 | +0.0749 [+0.0504, +0.0993] ahead | +0.0229 [-0.0009, +0.0474] not separated | -0.0166 [-0.0452, +0.0139] not separated | -0.0278 [-0.0552, -0.0017] not separated | +0.0133 [-0.0054, +0.0350] not separated |
| rbf: projection minus PCA | pls | rad-dino | -0.0135 [-0.0423, +0.0120] not separated | -0.0254 [-0.0456, -0.0037] not separated | -0.0446 [-0.0729, -0.0106] not separated | -0.0660 [-0.0943, -0.0319] not separated | -0.0374 [-0.0595, -0.0119] not separated |
| lin: projection minus PCA | pls | medsiglip-448-v2 | +0.0653 [+0.0448, +0.0863] ahead | +0.0311 [+0.0111, +0.0516] not separated | -0.0113 [-0.0245, +0.0021] not separated | -0.0372 [-0.0636, -0.0129] not separated | +0.0120 [-0.0021, +0.0280] not separated |
| lin: projection minus PCA | pls | rad-dino | +0.0051 [-0.0217, +0.0279] not separated | -0.0240 [-0.0483, +0.0032] not separated | -0.0452 [-0.0656, -0.0222] not separated | -0.0637 [-0.0889, -0.0380] behind | -0.0319 [-0.0526, -0.0101] not separated |
| change of q minus change of rbf | pls | medsiglip-448-v2 | -0.0041 [-0.0171, +0.0081] tie | +0.0165 [+0.0063, +0.0261] not separated | +0.0131 [+0.0017, +0.0247] not separated | +0.0078 [-0.0033, +0.0208] not separated | +0.0083 [+0.0029, +0.0136] ahead |
| change of q minus change of rbf | pls | rad-dino | +0.0197 [+0.0117, +0.0285] ahead | -0.0090 [-0.0239, +0.0053] not separated | -0.0004 [-0.0126, +0.0122] tie | +0.0019 [-0.0132, +0.0172] tie | +0.0031 [-0.0040, +0.0098] tie |
| q minus rbf, same features | lda | medsiglip-448-v2 | -0.0003 [-0.0072, +0.0063] tie | +0.0036 [-0.0050, +0.0145] tie | +0.0062 [-0.0013, +0.0155] tie | -0.0094 [-0.0182, -0.0010] tie | -0.0000 [-0.0049, +0.0058] tie |
| q minus rbf, same features | lda | rad-dino | +0.0004 [-0.0040, +0.0057] tie | -0.0009 [-0.0082, +0.0068] tie | -0.0056 [-0.0137, +0.0008] tie | -0.0054 [-0.0103, -0.0006] tie | -0.0029 [-0.0063, +0.0008] tie |
| q minus lin, same features | lda | medsiglip-448-v2 | +0.0038 [-0.0041, +0.0119] tie | +0.0052 [-0.0060, +0.0195] tie | +0.0083 [-0.0012, +0.0175] tie | +0.0016 [-0.0137, +0.0156] tie | +0.0047 [-0.0048, +0.0144] tie |
| q minus lin, same features | lda | rad-dino | +0.0013 [-0.0055, +0.0079] tie | +0.0021 [-0.0071, +0.0112] tie | -0.0016 [-0.0062, +0.0028] tie | +0.0013 [-0.0051, +0.0085] tie | +0.0008 [-0.0038, +0.0054] tie |
| q minus nested CV-tuned rbf, same features | lda | medsiglip-448-v2 | -0.0158 [-0.0346, +0.0047] not separated | -0.0263 [-0.0423, -0.0068] not separated | -0.0298 [-0.0447, -0.0142] behind | -0.0363 [-0.0499, -0.0219] behind | -0.0270 [-0.0395, -0.0138] behind |
| q minus nested CV-tuned rbf, same features | lda | rad-dino | -0.0212 [-0.0328, -0.0107] behind | -0.0264 [-0.0390, -0.0133] behind | -0.0292 [-0.0397, -0.0188] behind | -0.0172 [-0.0267, -0.0083] behind | -0.0235 [-0.0323, -0.0154] behind |
| q minus svm_rbf_cv on PCA (bar) | lda | medsiglip-448-v2 | +0.0175 [-0.0098, +0.0434] not separated | -0.0147 [-0.0511, +0.0219] not separated | -0.0484 [-0.0641, -0.0353] behind | -0.0581 [-0.0705, -0.0455] behind | -0.0259 [-0.0465, -0.0068] not separated |
| q minus svm_rbf_cv on PCA (bar) | lda | rad-dino | -0.0055 [-0.0269, +0.0141] not separated | -0.0106 [-0.0388, +0.0150] not separated | -0.0260 [-0.0537, +0.0010] not separated | -0.0354 [-0.0506, -0.0200] behind | -0.0194 [-0.0415, +0.0013] not separated |
| q minus svm_linear_bal on PCA (bar) | lda | medsiglip-448-v2 | +0.0049 [-0.0264, +0.0366] not separated | -0.0106 [-0.0418, +0.0207] not separated | -0.0468 [-0.0620, -0.0313] behind | -0.0562 [-0.0715, -0.0416] behind | -0.0272 [-0.0476, -0.0062] not separated |
| q minus svm_linear_bal on PCA (bar) | lda | rad-dino | +0.0108 [-0.0137, +0.0349] not separated | -0.0048 [-0.0354, +0.0234] not separated | -0.0085 [-0.0330, +0.0128] not separated | -0.0307 [-0.0527, -0.0099] not separated | -0.0083 [-0.0324, +0.0129] not separated |
| q: projection minus PCA | lda | medsiglip-448-v2 | +0.0105 [-0.0169, +0.0375] not separated | -0.0074 [-0.0359, +0.0204] not separated | -0.0364 [-0.0547, -0.0186] behind | -0.0414 [-0.0623, -0.0181] not separated | -0.0187 [-0.0389, +0.0007] not separated |
| q: projection minus PCA | lda | rad-dino | +0.0021 [-0.0205, +0.0226] not separated | -0.0197 [-0.0501, +0.0072] not separated | -0.0263 [-0.0533, +0.0028] not separated | -0.0375 [-0.0640, -0.0118] not separated | -0.0203 [-0.0448, +0.0033] not separated |
| rbf: projection minus PCA | lda | medsiglip-448-v2 | +0.0189 [-0.0046, +0.0439] not separated | -0.0159 [-0.0465, +0.0144] not separated | -0.0466 [-0.0698, -0.0230] not separated | -0.0369 [-0.0587, -0.0166] not separated | -0.0201 [-0.0392, -0.0005] not separated |
| rbf: projection minus PCA | lda | rad-dino | -0.0096 [-0.0328, +0.0109] not separated | -0.0148 [-0.0428, +0.0096] not separated | -0.0194 [-0.0446, +0.0087] not separated | -0.0327 [-0.0631, +0.0010] not separated | -0.0191 [-0.0424, +0.0050] not separated |
| lin: projection minus PCA | lda | medsiglip-448-v2 | +0.0011 [-0.0312, +0.0316] not separated | -0.0158 [-0.0438, +0.0104] not separated | -0.0551 [-0.0706, -0.0407] behind | -0.0578 [-0.0711, -0.0435] behind | -0.0319 [-0.0525, -0.0121] behind |
| lin: projection minus PCA | lda | rad-dino | +0.0095 [-0.0188, +0.0356] not separated | -0.0069 [-0.0328, +0.0180] not separated | -0.0069 [-0.0309, +0.0149] not separated | -0.0321 [-0.0547, -0.0097] not separated | -0.0091 [-0.0330, +0.0128] not separated |
| change of q minus change of rbf | lda | medsiglip-448-v2 | -0.0084 [-0.0227, +0.0062] not separated | +0.0085 [-0.0015, +0.0217] not separated | +0.0103 [-0.0063, +0.0294] not separated | -0.0046 [-0.0159, +0.0068] tie | +0.0015 [-0.0048, +0.0092] tie |
| change of q minus change of rbf | lda | rad-dino | +0.0117 [+0.0052, +0.0180] tie | -0.0048 [-0.0182, +0.0080] tie | -0.0069 [-0.0139, +0.0005] tie | -0.0048 [-0.0221, +0.0107] not separated | -0.0012 [-0.0068, +0.0040] tie |
| q minus rbf, same features | pls_perm | medsiglip-448-v2 | -0.0011 [-0.0109, +0.0087] tie | -0.0060 [-0.0194, +0.0053] tie | +0.0009 [-0.0125, +0.0141] tie | +0.0015 [-0.0046, +0.0071] tie | -0.0012 [-0.0080, +0.0065] tie |
| q minus rbf, same features | pls_perm | rad-dino | +0.0125 [-0.0042, +0.0281] not separated | +0.0046 [-0.0068, +0.0146] tie | -0.0043 [-0.0102, +0.0013] tie | -0.0039 [-0.0144, +0.0070] tie | +0.0022 [-0.0053, +0.0089] tie |
| q minus lin, same features | pls_perm | medsiglip-448-v2 | -0.0058 [-0.0171, +0.0080] tie | -0.0064 [-0.0203, +0.0057] not separated | -0.0113 [-0.0223, -0.0014] not separated | -0.0196 [-0.0346, -0.0042] not separated | -0.0108 [-0.0178, -0.0041] behind |
| q minus lin, same features | pls_perm | rad-dino | +0.0045 [-0.0059, +0.0161] tie | +0.0069 [-0.0056, +0.0182] tie | +0.0092 [-0.0121, +0.0316] not separated | +0.0012 [-0.0255, +0.0299] not separated | +0.0054 [-0.0068, +0.0174] tie |
| q minus nested CV-tuned rbf, same features | pls_perm | medsiglip-448-v2 | -0.0014 [-0.0092, +0.0054] tie | +0.0002 [-0.0153, +0.0136] tie | -0.0068 [-0.0208, +0.0061] not separated | -0.0181 [-0.0302, -0.0037] not separated | -0.0065 [-0.0131, +0.0003] tie |
| q minus nested CV-tuned rbf, same features | pls_perm | rad-dino | +0.0284 [+0.0019, +0.0693] not separated | +0.0045 [-0.0038, +0.0119] tie | -0.0015 [-0.0161, +0.0150] tie | -0.0053 [-0.0314, +0.0200] not separated | +0.0065 [-0.0065, +0.0203] not separated |
| q minus svm_rbf_cv on PCA (bar) | pls_perm | medsiglip-448-v2 | -0.0015 [-0.0266, +0.0290] not separated | -0.0149 [-0.0397, +0.0120] not separated | -0.0352 [-0.0467, -0.0226] behind | -0.0281 [-0.0420, -0.0147] behind | -0.0199 [-0.0327, -0.0070] behind |
| q minus svm_rbf_cv on PCA (bar) | pls_perm | rad-dino | -0.0479 [-0.0669, -0.0295] behind | -0.0274 [-0.0428, -0.0109] not separated | -0.0263 [-0.0547, -0.0037] not separated | -0.0201 [-0.0385, -0.0001] not separated | -0.0304 [-0.0473, -0.0141] behind |
| q minus svm_linear_bal on PCA (bar) | pls_perm | medsiglip-448-v2 | -0.0140 [-0.0355, +0.0077] not separated | -0.0108 [-0.0298, +0.0053] not separated | -0.0336 [-0.0457, -0.0220] behind | -0.0262 [-0.0475, -0.0092] behind | -0.0211 [-0.0367, -0.0090] behind |
| q minus svm_linear_bal on PCA (bar) | pls_perm | rad-dino | -0.0316 [-0.0489, -0.0146] not separated | -0.0215 [-0.0403, -0.0015] not separated | -0.0089 [-0.0389, +0.0190] not separated | -0.0154 [-0.0377, +0.0073] not separated | -0.0193 [-0.0377, -0.0024] not separated |
| q: projection minus PCA | pls_perm | medsiglip-448-v2 | -0.0084 [-0.0322, +0.0182] not separated | -0.0075 [-0.0337, +0.0171] not separated | -0.0232 [-0.0392, -0.0047] not separated | -0.0114 [-0.0327, +0.0114] not separated | -0.0126 [-0.0277, +0.0015] not separated |
| q: projection minus PCA | pls_perm | rad-dino | -0.0403 [-0.0560, -0.0250] behind | -0.0364 [-0.0542, -0.0188] behind | -0.0266 [-0.0553, -0.0026] not separated | -0.0222 [-0.0404, -0.0022] not separated | -0.0314 [-0.0480, -0.0155] behind |
| rbf: projection minus PCA | pls_perm | medsiglip-448-v2 | +0.0007 [-0.0221, +0.0273] not separated | -0.0064 [-0.0253, +0.0122] not separated | -0.0282 [-0.0463, -0.0098] not separated | -0.0178 [-0.0356, -0.0000] not separated | -0.0129 [-0.0230, -0.0037] behind |
| rbf: projection minus PCA | pls_perm | rad-dino | -0.0641 [-0.0771, -0.0505] behind | -0.0370 [-0.0567, -0.0165] not separated | -0.0210 [-0.0455, -0.0010] not separated | -0.0189 [-0.0372, -0.0008] not separated | -0.0353 [-0.0487, -0.0219] behind |
| lin: projection minus PCA | pls_perm | medsiglip-448-v2 | -0.0083 [-0.0252, +0.0091] not separated | -0.0043 [-0.0181, +0.0064] tie | -0.0223 [-0.0338, -0.0086] not separated | -0.0066 [-0.0229, +0.0095] not separated | -0.0104 [-0.0213, -0.0016] not separated |
| lin: projection minus PCA | pls_perm | rad-dino | -0.0361 [-0.0518, -0.0187] not separated | -0.0284 [-0.0477, -0.0098] not separated | -0.0180 [-0.0321, -0.0048] not separated | -0.0166 [-0.0353, +0.0015] not separated | -0.0248 [-0.0369, -0.0131] behind |
| change of q minus change of rbf | pls_perm | medsiglip-448-v2 | -0.0091 [-0.0228, +0.0059] not separated | -0.0011 [-0.0194, +0.0149] tie | +0.0050 [-0.0150, +0.0255] not separated | +0.0063 [-0.0045, +0.0198] tie | +0.0003 [-0.0076, +0.0092] tie |
| change of q minus change of rbf | pls_perm | rad-dino | +0.0238 [+0.0072, +0.0394] not separated | +0.0006 [-0.0148, +0.0142] tie | -0.0056 [-0.0154, +0.0067] tie | -0.0033 [-0.0231, +0.0156] not separated | +0.0039 [-0.0066, +0.0148] tie |

## Issue 56: rows ahead or behind for the same-features contrasts, any metric

| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| pls | f1 | q minus rbf, same features | medsiglip-448-v2 | all q | +0.0069 | [+0.0038, +0.0096] | 9 / 1 | 0.0078 | ahead |
| pls | f1 | q minus lin, same features | rad-dino | q11 | +0.0180 | [+0.0126, +0.0247] | 10 / 0 | 0.0156 | ahead |
| pls | f1 | q minus lin, same features | rad-dino | all q | +0.0097 | [+0.0063, +0.0133] | 10 / 0 | 0.0039 | ahead |
| pls | f1 | change of q minus change of rbf | medsiglip-448-v2 | all q | +0.0083 | [+0.0029, +0.0136] | 8 / 2 | 0.0391 | ahead |
| pls | f1 | change of q minus change of rbf | rad-dino | q4 | +0.0197 | [+0.0117, +0.0285] | 9 / 1 | 0.0312 | ahead |
| lda | f1 | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0298 | [-0.0447, -0.0142] | 2 / 8 | 0.0469 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0363 | [-0.0499, -0.0219] | 1 / 9 | 0.0273 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0270 | [-0.0395, -0.0138] | 2 / 8 | 0.0078 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0212 | [-0.0328, -0.0107] | 0 / 9 | 0.0273 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0264 | [-0.0390, -0.0133] | 2 / 8 | 0.0469 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0292 | [-0.0397, -0.0188] | 0 / 10 | 0.0156 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0172 | [-0.0267, -0.0083] | 1 / 9 | 0.0293 | behind |
| lda | f1 | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0235 | [-0.0323, -0.0154] | 0 / 10 | 0.0039 | behind |
| lda | f1 | change of q minus change of lin | medsiglip-448-v2 | all q | +0.0132 | [+0.0091, +0.0170] | 10 / 0 | 0.0039 | ahead |
| pls_perm | f1 | q minus lin, same features | medsiglip-448-v2 | all q | -0.0108 | [-0.0178, -0.0041] | 1 / 9 | 0.0195 | behind |
| pca | auc | q minus rbf, same features | medsiglip-448-v2 | q16 | -0.0033 | [-0.0047, -0.0020] | 0 / 10 | 0.0156 | behind |
| pca | auc | q minus lin, same features | medsiglip-448-v2 | q16 | -0.0193 | [-0.0264, -0.0122] | 1 / 9 | 0.0312 | behind |
| pca | auc | q minus lin, same features | medsiglip-448-v2 | all q | -0.0130 | [-0.0213, -0.0037] | 1 / 9 | 0.0430 | behind |
| pca | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0153 | [-0.0232, -0.0087] | 0 / 10 | 0.0156 | behind |
| pca | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0108 | [-0.0179, -0.0044] | 1 / 9 | 0.0273 | behind |
| pls | auc | q minus rbf, same features | rad-dino | q4 | +0.0123 | [+0.0066, +0.0180] | 9 / 1 | 0.0469 | ahead |
| pls | auc | q minus rbf, same features | rad-dino | all q | +0.0032 | [+0.0017, +0.0046] | 9 / 1 | 0.0117 | ahead |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q4 | -0.0051 | [-0.0095, -0.0012] | 3 / 7 | 0.0469 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q8 | -0.0138 | [-0.0221, -0.0073] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0205 | [-0.0316, -0.0118] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0257 | [-0.0369, -0.0152] | 1 / 9 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0163 | [-0.0241, -0.0107] | 0 / 10 | 0.0039 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0195 | [-0.0260, -0.0131] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0248 | [-0.0343, -0.0159] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0352 | [-0.0452, -0.0257] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0321 | [-0.0402, -0.0243] | 0 / 10 | 0.0156 | behind |
| pls | auc | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0279 | [-0.0359, -0.0206] | 0 / 10 | 0.0039 | behind |
| pls | auc | change of q minus change of lin | medsiglip-448-v2 | q16 | +0.0216 | [+0.0143, +0.0276] | 9 / 1 | 0.0312 | ahead |
| pls | auc | change of q minus change of lin | medsiglip-448-v2 | all q | +0.0116 | [+0.0055, +0.0172] | 9 / 1 | 0.0195 | ahead |
| lda | auc | q minus rbf, same features | rad-dino | q11 | -0.0026 | [-0.0035, -0.0017] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus rbf, same features | rad-dino | q16 | -0.0055 | [-0.0074, -0.0038] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q4 | -0.0270 | [-0.0338, -0.0197] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q8 | -0.0363 | [-0.0444, -0.0286] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0510 | [-0.0576, -0.0443] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0459 | [-0.0554, -0.0363] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0401 | [-0.0470, -0.0331] | 0 / 10 | 0.0039 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0124 | [-0.0190, -0.0053] | 1 / 9 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0240 | [-0.0308, -0.0171] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0221 | [-0.0310, -0.0139] | 0 / 10 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0249 | [-0.0348, -0.0156] | 1 / 9 | 0.0156 | behind |
| lda | auc | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0208 | [-0.0281, -0.0139] | 0 / 10 | 0.0039 | behind |
| lda | auc | change of q minus change of lin | medsiglip-448-v2 | q16 | +0.0272 | [+0.0181, +0.0357] | 10 / 0 | 0.0156 | ahead |
| pls_perm | auc | q minus lin, same features | medsiglip-448-v2 | q11 | -0.0165 | [-0.0254, -0.0088] | 1 / 9 | 0.0312 | behind |
| pls_perm | auc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0094 | [-0.0153, -0.0034] | 1 / 9 | 0.0391 | behind |
| pls | acc | q minus rbf, same features | medsiglip-448-v2 | all q | +0.0061 | [+0.0023, +0.0099] | 8 / 1 | 0.0391 | ahead |
| pls | acc | q minus lin, same features | rad-dino | q11 | +0.0152 | [+0.0118, +0.0181] | 10 / 0 | 0.0156 | ahead |
| pls | acc | q minus lin, same features | rad-dino | all q | +0.0063 | [+0.0039, +0.0087] | 9 / 0 | 0.0078 | ahead |
| pls | acc | change of q minus change of lin | medsiglip-448-v2 | q16 | +0.0168 | [+0.0084, +0.0265] | 9 / 1 | 0.0469 | ahead |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q8 | -0.0227 | [-0.0357, -0.0080] | 2 / 8 | 0.0430 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q11 | -0.0299 | [-0.0392, -0.0198] | 0 / 9 | 0.0312 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | q16 | -0.0240 | [-0.0341, -0.0143] | 0 / 9 | 0.0312 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | medsiglip-448-v2 | all q | -0.0212 | [-0.0313, -0.0114] | 1 / 9 | 0.0078 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q4 | -0.0211 | [-0.0320, -0.0105] | 0 / 9 | 0.0312 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q8 | -0.0253 | [-0.0375, -0.0143] | 0 / 9 | 0.0312 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q11 | -0.0240 | [-0.0345, -0.0143] | 0 / 9 | 0.0312 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | q16 | -0.0156 | [-0.0240, -0.0072] | 1 / 9 | 0.0312 | behind |
| lda | acc | q minus nested CV-tuned rbf, same features | rad-dino | all q | -0.0215 | [-0.0302, -0.0136] | 0 / 9 | 0.0078 | behind |
| lda | acc | change of q minus change of lin | medsiglip-448-v2 | q11 | +0.0286 | [+0.0181, +0.0392] | 10 / 0 | 0.0156 | ahead |
| lda | acc | change of q minus change of lin | medsiglip-448-v2 | all q | +0.0097 | [+0.0051, +0.0147] | 9 / 1 | 0.0117 | ahead |

## Issue 56: leakage check

| projection | units | fit_rows_equal_train | max_train_projection_diff | pca_arm_maxdiff_vs_control | train_minus_test_f1_q | train_minus_test_f1_rbf | train_minus_test_f1_lin |
|---|---|---|---|---|---|---|---|
| pca | 80 | 80 | 0.0e+00 | 0.0e+00 | 0.073 | 0.072 | 0.018 |
| pls | 80 | 80 | 0.0e+00 |  | 0.223 | 0.234 | 0.197 |
| lda | 80 | 80 | 0.0e+00 |  | 0.272 | 0.269 | 0.250 |
| pls_perm | 80 | 80 | 0.0e+00 |  | 0.077 | 0.093 | 0.007 |

## Issue 57: outcome by the rule of the runbook

- **rule cv (cross-validated F1): outcome O1, no lift above the balanced RBF in any cell.** Features switched off: 0.53 of q on average (share 0.054 of all features over 80 searches). Per-feature quantum minus balanced RBF: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0132 to +0.0055 F1. Per-feature minus global bandwidth, same rule: ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0054 to +0.0056 F1. Per-feature minus the kernel of the paper (beta 1): ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0085 to +0.0096 F1. Per-feature quantum minus per-feature RBF, same rule: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0029 to +0.0133 F1. Per-feature RBF minus balanced RBF: ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0131 to +0.0016 F1. Per-feature quantum minus the CV-tuned RBF (bar): ahead in 0, behind in 0, tie in 8, not separated in 0 of 8 cells; cell means -0.0095 to +0.0052 F1. Per-feature quantum minus the balanced linear SVM (bar): ahead in 0, behind in 0, tie in 4, not separated in 4 of 8 cells; cell means -0.0141 to +0.0142 F1. Same rule on AUC: per-feature quantum minus balanced RBF: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0077 to +0.0141 AUC; per-feature quantum minus per-feature RBF: ahead in 1, behind in 0, tie in 4, not separated in 3 of 8 cells; cell means +0.0015 to +0.0157 AUC (ahead: rad-dino q11).
- **rule kta (kernel-target alignment): outcome O1, no lift above the balanced RBF in any cell.** Features switched off: 2.25 of q on average (share 0.231 of all features over 80 searches). Per-feature quantum minus balanced RBF: ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0168 to +0.0157 F1. Per-feature minus global bandwidth, same rule: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0126 to +0.0148 F1. Per-feature minus the kernel of the paper (beta 1): ahead in 0, behind in 0, tie in 3, not separated in 5 of 8 cells; cell means -0.0163 to +0.0205 F1. Per-feature quantum minus per-feature RBF, same rule: ahead in 0, behind in 0, tie in 7, not separated in 1 of 8 cells; cell means -0.0064 to +0.0164 F1. Per-feature RBF minus balanced RBF: ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0182 to +0.0079 F1. Per-feature quantum minus the CV-tuned RBF (bar): ahead in 0, behind in 0, tie in 6, not separated in 2 of 8 cells; cell means -0.0138 to +0.0060 F1. Per-feature quantum minus the balanced linear SVM (bar): ahead in 0, behind in 0, tie in 5, not separated in 3 of 8 cells; cell means -0.0137 to +0.0109 F1. Same rule on AUC: per-feature quantum minus balanced RBF: ahead in 2, behind in 0, tie in 3, not separated in 3 of 8 cells; cell means -0.0130 to +0.0128 AUC (ahead: medsiglip-448-v2 q11, medsiglip-448-v2 q4); per-feature quantum minus per-feature RBF: ahead in 2, behind in 0, tie in 6, not separated in 0 of 8 cells; cell means +0.0008 to +0.0133 AUC (ahead: medsiglip-448-v2 q11, medsiglip-448-v2 q16).

## Issue 57: bandwidth profiles, quantum kernel

| rule | encoder | q | n | mean value per feature (1 to q) | share of seeds switched off per feature | mean number switched off | global value chosen (value:seeds) | criterion start | criterion final | criterion global | evaluations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cv | medsiglip-448-v2 | 4 | 10 | 0.40 0.65 0.57 0.33 | 0.0 0.0 0.1 0.3 | 0.40 | 0.25:6 0.5:1 1:3 2:0 | 0.5066 | 0.5211 | 0.5152 | 28 |
| cv | medsiglip-448-v2 | 8 | 10 | 0.68 0.80 0.40 0.42 0.47 0.62 0.55 0.45 | 0.0 0.0 0.1 0.1 0.0 0.0 0.0 0.1 | 0.30 | 0.25:5 0.5:3 1:2 2:0 | 0.5392 | 0.5495 | 0.5420 | 48 |
| cv | medsiglip-448-v2 | 11 | 10 | 0.55 0.62 0.53 0.60 0.65 0.47 0.47 0.55 0.42 0.50 0.50 | 0.0 0.1 0.1 0.1 0.0 0.1 0.1 0.1 0.1 0.0 0.0 | 0.70 | 0.25:3 0.5:6 1:1 2:0 | 0.5727 | 0.5844 | 0.5747 | 78 |
| cv | medsiglip-448-v2 | 16 | 10 | 0.38 0.72 0.42 0.42 0.62 0.38 0.53 0.60 0.47 0.60 0.57 0.45 0.53 0.47 0.47 0.47 | 0.0 0.0 0.2 0.1 0.0 0.3 0.0 0.0 0.1 0.0 0.1 0.1 0.0 0.0 0.0 0.0 | 0.90 | 0.25:2 0.5:8 1:0 2:0 | 0.5749 | 0.5898 | 0.5756 | 116 |
| cv | rad-dino | 4 | 10 | 0.42 1.00 0.88 1.10 | 0.0 0.1 0.0 0.0 | 0.10 | 0.25:2 0.5:1 1:4 2:3 | 0.5262 | 0.5371 | 0.5299 | 26 |
| cv | rad-dino | 8 | 10 | 0.72 1.07 0.68 0.62 0.40 0.53 0.42 0.50 | 0.0 0.0 0.0 0.0 0.0 0.0 0.1 0.0 | 0.10 | 0.25:1 0.5:3 1:6 2:0 | 0.5395 | 0.5499 | 0.5432 | 51 |
| cv | rad-dino | 11 | 10 | 0.30 0.75 0.53 0.65 0.53 0.62 0.57 0.40 0.47 0.42 0.70 | 0.0 0.1 0.1 0.0 0.0 0.0 0.1 0.1 0.0 0.1 0.0 | 0.50 | 0.25:5 0.5:3 1:2 2:0 | 0.5486 | 0.5640 | 0.5504 | 80 |
| cv | rad-dino | 16 | 10 | 0.72 0.55 0.45 0.45 0.50 0.45 0.70 0.57 0.68 0.42 0.55 0.40 0.38 0.50 0.53 0.42 | 0.0 0.2 0.1 0.0 0.1 0.1 0.0 0.0 0.0 0.2 0.0 0.2 0.1 0.0 0.1 0.1 | 1.20 | 0.25:3 0.5:7 1:0 2:0 | 0.5526 | 0.5704 | 0.5530 | 120 |
| kta | medsiglip-448-v2 | 4 | 10 | 0.60 1.05 0.23 0.45 | 0.0 0.0 0.3 0.0 | 0.30 | 0.25:1 0.5:5 1:4 2:0 | 0.0586 | 0.0618 | 0.0590 | 27 |
| kta | medsiglip-448-v2 | 8 | 10 | 0.55 0.90 0.23 0.42 0.55 0.38 0.35 0.42 | 0.0 0.0 0.2 0.0 0.1 0.2 0.2 0.0 | 0.70 | 0.25:0 0.5:7 1:3 2:0 | 0.0626 | 0.0669 | 0.0630 | 59 |
| kta | medsiglip-448-v2 | 11 | 10 | 0.60 0.85 0.23 0.50 0.55 0.45 0.33 0.45 0.40 0.70 0.25 | 0.0 0.0 0.3 0.0 0.1 0.2 0.1 0.0 0.1 0.0 0.3 | 1.10 | 0.25:0 0.5:5 1:5 2:0 | 0.0667 | 0.0723 | 0.0673 | 85 |
| kta | medsiglip-448-v2 | 16 | 10 | 0.70 1.10 0.35 0.55 0.65 0.57 0.45 0.60 0.53 0.85 0.30 0.15 0.12 0.25 0.35 0.25 | 0.0 0.0 0.0 0.0 0.1 0.1 0.2 0.0 0.0 0.0 0.2 0.6 0.7 0.3 0.0 0.2 | 2.40 | 0.25:0 0.5:7 1:3 2:0 | 0.0629 | 0.0724 | 0.0632 | 126 |
| kta | rad-dino | 4 | 10 | 0.47 0.25 0.80 0.30 | 0.0 0.5 0.1 0.3 | 0.90 | 0.25:5 0.5:5 1:0 2:0 | 0.0615 | 0.0697 | 0.0618 | 27 |
| kta | rad-dino | 8 | 10 | 0.75 0.40 1.15 0.45 0.25 0.30 0.15 0.17 | 0.0 0.3 0.1 0.3 0.5 0.3 0.5 0.6 | 2.60 | 0.25:5 0.5:5 1:0 2:0 | 0.0555 | 0.0692 | 0.0558 | 61 |
| kta | rad-dino | 11 | 10 | 0.80 0.38 1.25 0.47 0.25 0.35 0.15 0.17 0.17 0.25 0.33 | 0.0 0.4 0.1 0.3 0.5 0.2 0.6 0.6 0.6 0.5 0.3 | 4.10 | 0.25:3 0.5:7 1:0 2:0 | 0.0529 | 0.0696 | 0.0530 | 86 |
| kta | rad-dino | 16 | 10 | 0.85 0.38 1.35 0.50 0.23 0.38 0.15 0.17 0.17 0.25 0.33 0.42 0.25 0.25 0.30 0.20 | 0.0 0.4 0.1 0.3 0.6 0.2 0.6 0.6 0.6 0.5 0.3 0.0 0.4 0.5 0.3 0.5 | 5.90 | 0.25:2 0.5:8 1:0 2:0 | 0.0500 | 0.0694 | 0.0501 | 126 |

## Issue 57: scale profiles, RBF control

| rule | encoder | q | n | mean value per feature (1 to q) | share of seeds switched off per feature | mean number switched off | global value chosen (value:seeds) | criterion start | criterion final | criterion global | evaluations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cv | medsiglip-448-v2 | 4 | 10 | 0.93 0.88 0.80 1.12 | 0.0 0.0 0.2 0.0 | 0.20 | 0.25:6 0.5:1 1:2 2:1 | 0.5061 | 0.5177 | 0.5155 | 26 |
| cv | medsiglip-448-v2 | 8 | 10 | 0.82 1.35 0.75 1.10 0.82 0.88 0.97 0.97 | 0.0 0.0 0.0 0.0 0.0 0.1 0.0 0.0 | 0.10 | 0.25:7 0.5:3 1:0 2:0 | 0.5314 | 0.5466 | 0.5427 | 54 |
| cv | medsiglip-448-v2 | 11 | 10 | 0.82 0.90 0.45 0.68 0.85 0.80 0.78 0.82 0.80 1.00 1.00 | 0.0 0.0 0.3 0.3 0.0 0.2 0.1 0.1 0.1 0.0 0.0 | 1.10 | 0.25:3 0.5:7 1:0 2:0 | 0.5639 | 0.5806 | 0.5742 | 77 |
| cv | medsiglip-448-v2 | 16 | 10 | 0.72 0.80 0.55 0.57 0.97 0.62 0.75 1.00 1.02 1.10 0.90 0.85 0.72 0.95 0.78 0.85 | 0.1 0.0 0.4 0.2 0.0 0.2 0.0 0.0 0.0 0.0 0.0 0.1 0.2 0.0 0.1 0.1 | 1.40 | 0.25:3 0.5:7 1:0 2:0 | 0.5612 | 0.5843 | 0.5755 | 115 |
| cv | rad-dino | 4 | 10 | 0.78 0.97 0.68 1.00 | 0.0 0.0 0.1 0.2 | 0.30 | 0.25:2 0.5:4 1:4 2:0 | 0.5261 | 0.5362 | 0.5306 | 27 |
| cv | rad-dino | 8 | 10 | 0.70 1.10 0.70 1.00 1.05 0.82 0.82 0.80 | 0.0 0.1 0.1 0.0 0.0 0.1 0.0 0.2 | 0.50 | 0.25:2 0.5:3 1:5 2:0 | 0.5339 | 0.5492 | 0.5433 | 53 |
| cv | rad-dino | 11 | 10 | 1.15 1.02 1.05 0.95 1.07 0.80 0.78 0.78 1.25 0.75 1.00 | 0.0 0.2 0.0 0.1 0.0 0.1 0.1 0.1 0.0 0.2 0.0 | 0.80 | 0.25:3 0.5:5 1:2 2:0 | 0.5422 | 0.5593 | 0.5518 | 80 |
| cv | rad-dino | 16 | 10 | 1.38 1.00 0.88 0.65 1.40 0.95 0.60 0.85 0.95 0.70 0.85 1.05 1.05 1.00 1.10 0.93 | 0.0 0.0 0.0 0.0 0.0 0.0 0.3 0.1 0.0 0.2 0.1 0.0 0.0 0.0 0.0 0.0 | 0.70 | 0.25:1 0.5:7 1:2 2:0 | 0.5458 | 0.5670 | 0.5543 | 109 |
| kta | medsiglip-448-v2 | 4 | 10 | 1.10 1.40 0.42 0.75 | 0.0 0.0 0.0 0.0 | 0.00 | 0.25:1 0.5:8 1:1 2:0 | 0.0552 | 0.0608 | 0.0572 | 28 |
| kta | medsiglip-448-v2 | 8 | 10 | 1.20 1.60 0.47 0.90 0.82 0.65 0.57 0.62 | 0.0 0.0 0.0 0.0 0.0 0.1 0.1 0.0 | 0.20 | 0.25:0 0.5:6 1:4 2:0 | 0.0598 | 0.0671 | 0.0603 | 61 |
| kta | medsiglip-448-v2 | 11 | 10 | 1.30 1.70 0.47 0.90 0.85 0.68 0.62 0.75 0.62 1.20 0.53 | 0.0 0.0 0.0 0.0 0.0 0.0 0.1 0.0 0.0 0.0 0.0 | 0.10 | 0.25:0 0.5:0 1:10 2:0 | 0.0657 | 0.0732 | 0.0657 | 85 |
| kta | medsiglip-448-v2 | 16 | 10 | 1.90 1.80 0.70 0.95 1.15 0.95 0.62 0.85 1.02 1.80 0.42 0.50 0.17 0.50 0.68 0.47 | 0.0 0.0 0.0 0.0 0.0 0.1 0.1 0.0 0.0 0.0 0.3 0.3 0.6 0.1 0.0 0.1 | 1.60 | 0.25:0 0.5:0 1:10 2:0 | 0.0600 | 0.0728 | 0.0600 | 127 |
| kta | rad-dino | 4 | 10 | 0.70 0.28 0.88 0.30 | 0.0 0.1 0.1 0.3 | 0.50 | 0.25:5 0.5:5 1:0 2:0 | 0.0527 | 0.0653 | 0.0600 | 31 |
| kta | rad-dino | 8 | 10 | 1.10 0.40 0.95 0.50 0.20 0.28 0.17 0.20 | 0.0 0.1 0.1 0.1 0.7 0.3 0.5 0.6 | 2.40 | 0.25:1 0.5:8 1:1 2:0 | 0.0467 | 0.0665 | 0.0500 | 65 |
| kta | rad-dino | 11 | 10 | 1.20 0.47 1.35 0.60 0.38 0.35 0.20 0.17 0.17 0.30 0.35 | 0.0 0.1 0.1 0.2 0.5 0.2 0.4 0.7 0.6 0.4 0.3 | 3.50 | 0.25:0 0.5:8 1:2 2:0 | 0.0448 | 0.0663 | 0.0468 | 89 |
| kta | rad-dino | 16 | 10 | 1.40 0.65 1.60 0.60 0.45 0.53 0.25 0.15 0.30 0.40 0.50 0.47 0.30 0.45 0.42 0.25 | 0.0 0.0 0.1 0.3 0.5 0.2 0.4 0.8 0.3 0.4 0.2 0.0 0.6 0.4 0.2 0.4 | 4.80 | 0.25:0 0.5:4 1:6 2:0 | 0.0433 | 0.0673 | 0.0437 | 129 |

## Issue 57: mean test F1

| encoder | q | q_b1 | q_b0.5 | q_g_cv | q_ard_cv | q_g_kta | q_ard_kta | rbf | rbf_g_cv | rbf_ard_cv | rbf_g_kta | rbf_ard_kta | lin | svm_linear_bal | svm_rbf_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.5059 | 0.5074 | 0.5027 | 0.4974 | 0.5014 | 0.4979 | 0.4979 | 0.4921 | 0.4995 | 0.4984 | 0.4943 | 0.5116 | 0.5116 | 0.4990 |
| medsiglip-448-v2 | 8 | 0.5225 | 0.5271 | 0.5247 | 0.5303 | 0.5279 | 0.5205 | 0.5274 | 0.5285 | 0.5210 | 0.5283 | 0.5269 | 0.5258 | 0.5258 | 0.5297 |
| medsiglip-448-v2 | 11 | 0.5493 | 0.5580 | 0.5581 | 0.5589 | 0.5525 | 0.5673 | 0.5534 | 0.5654 | 0.5511 | 0.5534 | 0.5510 | 0.5605 | 0.5605 | 0.5613 |
| medsiglip-448-v2 | 16 | 0.5496 | 0.5593 | 0.5625 | 0.5571 | 0.5624 | 0.5701 | 0.5544 | 0.5665 | 0.5476 | 0.5544 | 0.5623 | 0.5643 | 0.5643 | 0.5662 |
| rad-dino | 4 | 0.5218 | 0.5167 | 0.5246 | 0.5199 | 0.5139 | 0.5192 | 0.5330 | 0.5274 | 0.5200 | 0.5196 | 0.5161 | 0.5131 | 0.5131 | 0.5293 |
| rad-dino | 8 | 0.5387 | 0.5343 | 0.5387 | 0.5349 | 0.5326 | 0.5267 | 0.5347 | 0.5303 | 0.5216 | 0.5297 | 0.5234 | 0.5238 | 0.5238 | 0.5297 |
| rad-dino | 11 | 0.5445 | 0.5437 | 0.5397 | 0.5409 | 0.5391 | 0.5376 | 0.5428 | 0.5412 | 0.5357 | 0.5410 | 0.5314 | 0.5267 | 0.5267 | 0.5441 |
| rad-dino | 16 | 0.5571 | 0.5508 | 0.5497 | 0.5501 | 0.5534 | 0.5409 | 0.5577 | 0.5579 | 0.5530 | 0.5563 | 0.5395 | 0.5500 | 0.5500 | 0.5547 |

## Issue 57: mean test AUC

| encoder | q | q_b1 | q_b0.5 | q_g_cv | q_ard_cv | q_g_kta | q_ard_kta | rbf | rbf_g_cv | rbf_ard_cv | rbf_g_kta | rbf_ard_kta | lin | svm_linear_bal | svm_rbf_cv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | 0.6648 | 0.6744 | 0.6744 | 0.6695 | 0.6685 | 0.6733 | 0.6605 | 0.6643 | 0.6650 | 0.6704 | 0.6692 | 0.6722 | 0.6722 | 0.6702 |
| medsiglip-448-v2 | 8 | 0.6973 | 0.7092 | 0.7057 | 0.7070 | 0.7045 | 0.7046 | 0.6928 | 0.7085 | 0.6941 | 0.7014 | 0.6936 | 0.7079 | 0.7079 | 0.7043 |
| medsiglip-448-v2 | 11 | 0.7292 | 0.7420 | 0.7388 | 0.7375 | 0.7349 | 0.7387 | 0.7299 | 0.7401 | 0.7241 | 0.7299 | 0.7290 | 0.7439 | 0.7439 | 0.7405 |
| medsiglip-448-v2 | 16 | 0.7292 | 0.7424 | 0.7441 | 0.7409 | 0.7404 | 0.7432 | 0.7325 | 0.7452 | 0.7252 | 0.7325 | 0.7298 | 0.7485 | 0.7485 | 0.7460 |
| rad-dino | 4 | 0.6900 | 0.6934 | 0.6857 | 0.6911 | 0.6935 | 0.6880 | 0.6884 | 0.6888 | 0.6823 | 0.6917 | 0.6856 | 0.6939 | 0.6939 | 0.6875 |
| rad-dino | 8 | 0.7089 | 0.7103 | 0.7064 | 0.7056 | 0.7087 | 0.7021 | 0.7050 | 0.7058 | 0.6982 | 0.7076 | 0.6992 | 0.7077 | 0.7077 | 0.7044 |
| rad-dino | 11 | 0.7118 | 0.7159 | 0.7101 | 0.7134 | 0.7137 | 0.7023 | 0.7148 | 0.7115 | 0.7035 | 0.7146 | 0.7015 | 0.7109 | 0.7109 | 0.7109 |
| rad-dino | 16 | 0.7243 | 0.7261 | 0.7232 | 0.7200 | 0.7252 | 0.7147 | 0.7277 | 0.7236 | 0.7185 | 0.7256 | 0.7133 | 0.7205 | 0.7205 | 0.7209 |

## Issue 57: geometry and concentration of the quantum kernels

| encoder | q | method | n | f1 | g_rbf_to_q | s_q | kta | offdiag_mean | eff_rank |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | q_b1 | 10 | 0.5059 | 1.357 | 1.3 | 0.0577 | 0.4484 | 6.6 |
| medsiglip-448-v2 | 4 | q_b0.5 | 10 | 0.5074 | 2.023 | 1.3 | 0.0586 | 0.7900 | 2.3 |
| medsiglip-448-v2 | 4 | q_g_cv | 10 | 0.5027 | 2.020 | 1.6 | 0.0583 | 0.7806 | 3.0 |
| medsiglip-448-v2 | 4 | q_ard_cv | 10 | 0.4974 | 2.049 | 1.6 | 0.0454 | 0.7838 | 2.3 |
| medsiglip-448-v2 | 4 | q_g_kta | 10 | 0.5014 | 1.790 | 1.4 | 0.0590 | 0.6677 | 3.9 |
| medsiglip-448-v2 | 4 | q_ard_kta | 10 | 0.4979 | 1.909 | 1.2 | 0.0618 | 0.7118 | 2.9 |
| medsiglip-448-v2 | 8 | q_b1 | 10 | 0.5225 | 1.176 | 2.7 | 0.0619 | 0.2707 | 27.2 |
| medsiglip-448-v2 | 8 | q_b0.5 | 10 | 0.5271 | 2.052 | 2.1 | 0.0626 | 0.6863 | 4.1 |
| medsiglip-448-v2 | 8 | q_g_cv | 10 | 0.5247 | 2.119 | 2.5 | 0.0622 | 0.7150 | 7.5 |
| medsiglip-448-v2 | 8 | q_ard_cv | 10 | 0.5303 | 2.121 | 2.3 | 0.0543 | 0.6094 | 5.4 |
| medsiglip-448-v2 | 8 | q_g_kta | 10 | 0.5279 | 1.789 | 2.3 | 0.0630 | 0.5613 | 11.2 |
| medsiglip-448-v2 | 8 | q_ard_kta | 10 | 0.5205 | 2.082 | 1.9 | 0.0669 | 0.6682 | 4.6 |
| medsiglip-448-v2 | 11 | q_b1 | 10 | 0.5493 | 1.106 | 4.1 | 0.0669 | 0.1912 | 68.3 |
| medsiglip-448-v2 | 11 | q_b0.5 | 10 | 0.5580 | 1.973 | 2.9 | 0.0667 | 0.6230 | 6.2 |
| medsiglip-448-v2 | 11 | q_g_cv | 10 | 0.5581 | 2.053 | 3.2 | 0.0665 | 0.6573 | 10.9 |
| medsiglip-448-v2 | 11 | q_ard_cv | 10 | 0.5589 | 1.946 | 3.1 | 0.0554 | 0.5425 | 8.4 |
| medsiglip-448-v2 | 11 | q_g_kta | 10 | 0.5525 | 1.547 | 3.5 | 0.0673 | 0.4071 | 36.6 |
| medsiglip-448-v2 | 11 | q_ard_kta | 10 | 0.5673 | 1.959 | 2.6 | 0.0723 | 0.5769 | 7.9 |
| medsiglip-448-v2 | 16 | q_b1 | 10 | 0.5496 | 0.977 | 5.9 | 0.0622 | 0.1050 | 249.6 |
| medsiglip-448-v2 | 16 | q_b0.5 | 10 | 0.5593 | 1.808 | 3.4 | 0.0629 | 0.5273 | 12.2 |
| medsiglip-448-v2 | 16 | q_g_cv | 10 | 0.5625 | 1.945 | 3.4 | 0.0624 | 0.5911 | 10.3 |
| medsiglip-448-v2 | 16 | q_ard_cv | 10 | 0.5571 | 1.934 | 3.7 | 0.0497 | 0.4857 | 15.3 |
| medsiglip-448-v2 | 16 | q_g_kta | 10 | 0.5624 | 1.564 | 4.1 | 0.0632 | 0.4004 | 81.3 |
| medsiglip-448-v2 | 16 | q_ard_kta | 10 | 0.5701 | 1.866 | 2.9 | 0.0724 | 0.4410 | 19.3 |
| rad-dino | 4 | q_b1 | 10 | 0.5218 | 1.416 | 1.4 | 0.0585 | 0.5660 | 4.8 |
| rad-dino | 4 | q_b0.5 | 10 | 0.5167 | 2.019 | 1.7 | 0.0615 | 0.8512 | 1.9 |
| rad-dino | 4 | q_g_cv | 10 | 0.5246 | 1.669 | 1.8 | 0.0536 | 0.5861 | 8.0 |
| rad-dino | 4 | q_ard_cv | 10 | 0.5199 | 1.785 | 1.9 | 0.0368 | 0.7139 | 3.1 |
| rad-dino | 4 | q_g_kta | 10 | 0.5139 | 2.167 | 1.9 | 0.0618 | 0.9108 | 1.5 |
| rad-dino | 4 | q_ard_kta | 10 | 0.5192 | 2.016 | 1.4 | 0.0697 | 0.8443 | 1.9 |
| rad-dino | 8 | q_b1 | 10 | 0.5387 | 1.206 | 2.5 | 0.0515 | 0.3795 | 16.9 |
| rad-dino | 8 | q_b0.5 | 10 | 0.5343 | 1.946 | 2.2 | 0.0555 | 0.7605 | 3.1 |
| rad-dino | 8 | q_g_cv | 10 | 0.5387 | 1.647 | 2.4 | 0.0532 | 0.5596 | 9.7 |
| rad-dino | 8 | q_ard_cv | 10 | 0.5349 | 2.205 | 2.5 | 0.0343 | 0.6210 | 4.7 |
| rad-dino | 8 | q_g_kta | 10 | 0.5326 | 2.174 | 2.4 | 0.0558 | 0.8489 | 2.3 |
| rad-dino | 8 | q_ard_kta | 10 | 0.5267 | 1.923 | 1.5 | 0.0692 | 0.6811 | 3.6 |
| rad-dino | 11 | q_b1 | 10 | 0.5445 | 1.156 | 3.5 | 0.0490 | 0.2829 | 40.4 |
| rad-dino | 11 | q_b0.5 | 10 | 0.5437 | 1.889 | 2.5 | 0.0529 | 0.7002 | 4.5 |
| rad-dino | 11 | q_g_cv | 10 | 0.5397 | 1.998 | 2.8 | 0.0518 | 0.7234 | 9.5 |
| rad-dino | 11 | q_ard_cv | 10 | 0.5409 | 1.948 | 3.0 | 0.0278 | 0.6311 | 6.1 |
| rad-dino | 11 | q_g_kta | 10 | 0.5391 | 2.057 | 2.6 | 0.0530 | 0.7648 | 3.7 |
| rad-dino | 11 | q_ard_kta | 10 | 0.5376 | 1.947 | 1.7 | 0.0696 | 0.6267 | 5.1 |
| rad-dino | 16 | q_b1 | 10 | 0.5571 | 1.095 | 4.9 | 0.0468 | 0.1823 | 123.8 |
| rad-dino | 16 | q_b0.5 | 10 | 0.5508 | 1.634 | 3.0 | 0.0500 | 0.6193 | 7.8 |
| rad-dino | 16 | q_g_cv | 10 | 0.5497 | 1.812 | 3.0 | 0.0500 | 0.6994 | 6.0 |
| rad-dino | 16 | q_ard_cv | 10 | 0.5501 | 2.002 | 3.4 | 0.0310 | 0.5222 | 10.2 |
| rad-dino | 16 | q_g_kta | 10 | 0.5534 | 1.756 | 3.0 | 0.0501 | 0.6710 | 6.7 |
| rad-dino | 16 | q_ard_kta | 10 | 0.5409 | 1.964 | 2.1 | 0.0694 | 0.5657 | 7.3 |

## Issue 57: paired comparison (test F1)

| contrast | variant | encoder | q = 4 | q = 8 | q = 11 | q = 16 | all q |
|---|---|---|---|---|---|---|---|
| q per-feature minus balanced rbf | rule cv | medsiglip-448-v2 | -0.0005 [-0.0151, +0.0131] tie | +0.0028 [-0.0062, +0.0117] tie | +0.0055 [-0.0041, +0.0160] tie | +0.0026 [-0.0113, +0.0165] tie | +0.0026 [-0.0044, +0.0090] tie |
| q per-feature minus balanced rbf | rule cv | rad-dino | -0.0132 [-0.0217, -0.0054] not separated | +0.0002 [-0.0094, +0.0092] tie | -0.0019 [-0.0201, +0.0186] not separated | -0.0076 [-0.0289, +0.0112] not separated | -0.0056 [-0.0155, +0.0046] tie |
| q per-feature minus q global, same rule | rule cv | medsiglip-448-v2 | -0.0053 [-0.0148, +0.0029] tie | +0.0056 [-0.0012, +0.0125] tie | +0.0008 [-0.0095, +0.0112] tie | -0.0054 [-0.0138, +0.0021] tie | -0.0011 [-0.0061, +0.0042] tie |
| q per-feature minus q global, same rule | rule cv | rad-dino | -0.0048 [-0.0112, +0.0011] tie | -0.0037 [-0.0118, +0.0039] tie | +0.0012 [-0.0105, +0.0131] tie | +0.0004 [-0.0108, +0.0125] tie | -0.0017 [-0.0075, +0.0042] tie |
| q per-feature minus q beta 1 | rule cv | medsiglip-448-v2 | -0.0085 [-0.0178, +0.0011] tie | +0.0078 [-0.0026, +0.0179] tie | +0.0096 [-0.0047, +0.0221] not separated | +0.0074 [-0.0086, +0.0251] not separated | +0.0041 [-0.0048, +0.0126] tie |
| q per-feature minus q beta 1 | rule cv | rad-dino | -0.0019 [-0.0122, +0.0081] tie | -0.0038 [-0.0135, +0.0063] tie | -0.0036 [-0.0231, +0.0152] not separated | -0.0070 [-0.0273, +0.0110] not separated | -0.0041 [-0.0164, +0.0072] tie |
| q per-feature minus rbf per-feature, same rule | rule cv | medsiglip-448-v2 | -0.0021 [-0.0146, +0.0105] tie | +0.0093 [+0.0018, +0.0191] tie | +0.0078 [-0.0050, +0.0219] not separated | +0.0094 [+0.0001, +0.0196] tie | +0.0061 [+0.0031, +0.0092] ahead |
| q per-feature minus rbf per-feature, same rule | rule cv | rad-dino | -0.0001 [-0.0090, +0.0098] tie | +0.0133 [+0.0040, +0.0236] not separated | +0.0052 [-0.0095, +0.0218] not separated | -0.0029 [-0.0175, +0.0102] tie | +0.0039 [-0.0028, +0.0112] tie |
| rbf per-feature minus balanced rbf | rule cv | medsiglip-448-v2 | +0.0016 [-0.0104, +0.0121] tie | -0.0065 [-0.0157, +0.0026] tie | -0.0023 [-0.0197, +0.0141] tie | -0.0068 [-0.0141, +0.0011] tie | -0.0035 [-0.0097, +0.0031] tie |
| rbf per-feature minus balanced rbf | rule cv | rad-dino | -0.0130 [-0.0252, -0.0028] not separated | -0.0131 [-0.0224, -0.0036] not separated | -0.0071 [-0.0180, +0.0029] tie | -0.0047 [-0.0166, +0.0066] tie | -0.0095 [-0.0167, -0.0035] behind |
| q per-feature minus svm_rbf_cv (bar) | rule cv | medsiglip-448-v2 | -0.0016 [-0.0113, +0.0081] tie | +0.0006 [-0.0076, +0.0111] tie | -0.0024 [-0.0100, +0.0052] tie | -0.0092 [-0.0198, +0.0015] tie | -0.0031 [-0.0084, +0.0028] tie |
| q per-feature minus svm_rbf_cv (bar) | rule cv | rad-dino | -0.0095 [-0.0192, -0.0006] tie | +0.0052 [-0.0060, +0.0165] tie | -0.0032 [-0.0134, +0.0059] tie | -0.0046 [-0.0136, +0.0082] tie | -0.0030 [-0.0092, +0.0041] tie |
| q per-feature minus svm_linear_bal (bar) | rule cv | medsiglip-448-v2 | -0.0141 [-0.0270, -0.0039] not separated | +0.0045 [-0.0059, +0.0147] tie | -0.0017 [-0.0133, +0.0114] tie | -0.0073 [-0.0248, +0.0082] not separated | -0.0046 [-0.0112, +0.0005] tie |
| q per-feature minus svm_linear_bal (bar) | rule cv | rad-dino | +0.0068 [-0.0005, +0.0152] tie | +0.0111 [-0.0032, +0.0253] not separated | +0.0142 [+0.0050, +0.0249] not separated | +0.0001 [-0.0106, +0.0121] tie | +0.0081 [+0.0007, +0.0151] tie |
| q global minus balanced rbf | rule cv | medsiglip-448-v2 | +0.0048 [-0.0087, +0.0170] tie | -0.0027 [-0.0143, +0.0081] tie | +0.0047 [-0.0082, +0.0179] tie | +0.0081 [-0.0033, +0.0201] not separated | +0.0037 [-0.0023, +0.0099] tie |
| q global minus balanced rbf | rule cv | rad-dino | -0.0084 [-0.0186, +0.0014] tie | +0.0039 [-0.0066, +0.0139] tie | -0.0031 [-0.0258, +0.0228] not separated | -0.0080 [-0.0272, +0.0100] not separated | -0.0039 [-0.0121, +0.0057] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule cv | medsiglip-448-v2 | +0.0053 [-0.0040, +0.0143] tie | +0.0018 [-0.0058, +0.0088] tie | -0.0065 [-0.0139, +0.0006] tie | -0.0094 [-0.0154, -0.0035] tie | -0.0022 [-0.0061, +0.0022] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule cv | rad-dino | -0.0076 [-0.0180, +0.0014] tie | +0.0046 [-0.0028, +0.0109] tie | -0.0003 [-0.0091, +0.0080] tie | -0.0078 [-0.0166, +0.0046] tie | -0.0028 [-0.0093, +0.0026] tie |
| q global minus rbf global, same rule (post hoc) | rule cv | medsiglip-448-v2 | +0.0106 [-0.0020, +0.0242] not separated | -0.0038 [-0.0157, +0.0051] tie | -0.0073 [-0.0129, -0.0007] tie | -0.0040 [-0.0121, +0.0042] tie | -0.0011 [-0.0076, +0.0057] tie |
| q global minus rbf global, same rule (post hoc) | rule cv | rad-dino | -0.0028 [-0.0147, +0.0075] tie | +0.0083 [+0.0019, +0.0157] tie | -0.0016 [-0.0126, +0.0082] tie | -0.0082 [-0.0209, +0.0035] not separated | -0.0011 [-0.0057, +0.0037] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule cv | medsiglip-448-v2 | +0.0037 [-0.0059, +0.0134] tie | -0.0050 [-0.0127, +0.0023] tie | -0.0032 [-0.0100, +0.0039] tie | -0.0037 [-0.0142, +0.0061] tie | -0.0021 [-0.0069, +0.0029] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule cv | rad-dino | -0.0047 [-0.0165, +0.0069] tie | +0.0090 [-0.0004, +0.0186] tie | -0.0045 [-0.0158, +0.0065] tie | -0.0050 [-0.0180, +0.0076] tie | -0.0013 [-0.0072, +0.0053] tie |
| q per-feature minus balanced rbf | rule kta | medsiglip-448-v2 | -0.0001 [-0.0136, +0.0140] tie | -0.0070 [-0.0195, +0.0050] tie | +0.0140 [+0.0026, +0.0268] not separated | +0.0157 [+0.0040, +0.0268] not separated | +0.0057 [-0.0031, +0.0132] tie |
| q per-feature minus balanced rbf | rule kta | rad-dino | -0.0138 [-0.0207, -0.0064] not separated | -0.0081 [-0.0165, +0.0009] tie | -0.0052 [-0.0252, +0.0161] not separated | -0.0168 [-0.0343, +0.0013] not separated | -0.0110 [-0.0206, -0.0013] not separated |
| q per-feature minus q global, same rule | rule kta | medsiglip-448-v2 | -0.0036 [-0.0106, +0.0035] tie | -0.0074 [-0.0176, +0.0012] tie | +0.0148 [-0.0008, +0.0292] not separated | +0.0077 [-0.0040, +0.0187] tie | +0.0029 [-0.0035, +0.0086] tie |
| q per-feature minus q global, same rule | rule kta | rad-dino | +0.0054 [-0.0092, +0.0213] not separated | -0.0059 [-0.0185, +0.0068] tie | -0.0016 [-0.0108, +0.0085] tie | -0.0126 [-0.0206, -0.0053] not separated | -0.0037 [-0.0113, +0.0042] tie |
| q per-feature minus q beta 1 | rule kta | medsiglip-448-v2 | -0.0081 [-0.0183, +0.0034] tie | -0.0020 [-0.0137, +0.0099] tie | +0.0181 [+0.0024, +0.0309] not separated | +0.0205 [+0.0071, +0.0358] not separated | +0.0071 [-0.0026, +0.0158] tie |
| q per-feature minus q beta 1 | rule kta | rad-dino | -0.0025 [-0.0114, +0.0087] tie | -0.0120 [-0.0227, -0.0024] not separated | -0.0069 [-0.0288, +0.0138] not separated | -0.0163 [-0.0363, -0.0003] not separated | -0.0094 [-0.0222, +0.0015] not separated |
| q per-feature minus rbf per-feature, same rule | rule kta | medsiglip-448-v2 | +0.0035 [-0.0085, +0.0160] tie | -0.0064 [-0.0160, +0.0039] tie | +0.0164 [+0.0070, +0.0255] not separated | +0.0078 [+0.0018, +0.0142] tie | +0.0053 [-0.0008, +0.0106] tie |
| q per-feature minus rbf per-feature, same rule | rule kta | rad-dino | +0.0031 [-0.0066, +0.0150] tie | +0.0033 [-0.0062, +0.0123] tie | +0.0062 [-0.0034, +0.0154] tie | +0.0013 [-0.0099, +0.0121] tie | +0.0035 [-0.0027, +0.0106] tie |
| rbf per-feature minus balanced rbf | rule kta | medsiglip-448-v2 | -0.0036 [-0.0128, +0.0063] tie | -0.0005 [-0.0124, +0.0112] tie | -0.0024 [-0.0134, +0.0096] tie | +0.0079 [-0.0046, +0.0191] tie | +0.0003 [-0.0055, +0.0065] tie |
| rbf per-feature minus balanced rbf | rule kta | rad-dino | -0.0169 [-0.0261, -0.0071] not separated | -0.0113 [-0.0170, -0.0049] tie | -0.0114 [-0.0281, +0.0065] not separated | -0.0182 [-0.0399, +0.0026] not separated | -0.0145 [-0.0229, -0.0057] behind |
| q per-feature minus svm_rbf_cv (bar) | rule kta | medsiglip-448-v2 | -0.0011 [-0.0129, +0.0108] tie | -0.0092 [-0.0218, +0.0060] not separated | +0.0060 [-0.0024, +0.0137] tie | +0.0039 [-0.0043, +0.0113] tie | -0.0001 [-0.0060, +0.0065] tie |
| q per-feature minus svm_rbf_cv (bar) | rule kta | rad-dino | -0.0101 [-0.0177, -0.0027] tie | -0.0030 [-0.0156, +0.0087] tie | -0.0066 [-0.0136, +0.0014] tie | -0.0138 [-0.0236, -0.0046] not separated | -0.0084 [-0.0157, -0.0022] tie |
| q per-feature minus svm_linear_bal (bar) | rule kta | medsiglip-448-v2 | -0.0137 [-0.0261, -0.0028] not separated | -0.0053 [-0.0145, +0.0058] tie | +0.0068 [-0.0019, +0.0155] tie | +0.0058 [-0.0056, +0.0170] tie | -0.0016 [-0.0068, +0.0044] tie |
| q per-feature minus svm_linear_bal (bar) | rule kta | rad-dino | +0.0062 [-0.0057, +0.0197] tie | +0.0028 [-0.0154, +0.0182] tie | +0.0109 [-0.0025, +0.0249] not separated | -0.0091 [-0.0210, +0.0025] not separated | +0.0027 [-0.0076, +0.0120] tie |
| q global minus balanced rbf | rule kta | medsiglip-448-v2 | +0.0035 [-0.0112, +0.0193] tie | +0.0004 [-0.0121, +0.0116] tie | -0.0008 [-0.0125, +0.0094] tie | +0.0080 [-0.0029, +0.0194] tie | +0.0028 [-0.0022, +0.0080] tie |
| q global minus balanced rbf | rule kta | rad-dino | -0.0192 [-0.0311, -0.0066] not separated | -0.0021 [-0.0090, +0.0046] tie | -0.0037 [-0.0249, +0.0200] not separated | -0.0043 [-0.0216, +0.0119] not separated | -0.0073 [-0.0179, +0.0035] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule kta | medsiglip-448-v2 | -0.0005 [-0.0073, +0.0069] tie | -0.0078 [-0.0193, +0.0030] tie | +0.0140 [+0.0026, +0.0268] not separated | +0.0157 [+0.0040, +0.0268] not separated | +0.0053 [-0.0007, +0.0111] tie |
| q per-feature minus rbf global, same rule (post hoc) | rule kta | rad-dino | -0.0003 [-0.0098, +0.0127] tie | -0.0030 [-0.0146, +0.0093] tie | -0.0034 [-0.0144, +0.0106] tie | -0.0154 [-0.0340, +0.0032] not separated | -0.0055 [-0.0149, +0.0034] tie |
| q global minus rbf global, same rule (post hoc) | rule kta | medsiglip-448-v2 | +0.0030 [-0.0036, +0.0113] tie | -0.0004 [-0.0096, +0.0078] tie | -0.0008 [-0.0125, +0.0094] tie | +0.0080 [-0.0029, +0.0194] tie | +0.0024 [-0.0025, +0.0069] tie |
| q global minus rbf global, same rule (post hoc) | rule kta | rad-dino | -0.0057 [-0.0160, +0.0027] tie | +0.0029 [-0.0052, +0.0104] tie | -0.0018 [-0.0119, +0.0112] tie | -0.0029 [-0.0195, +0.0124] tie | -0.0019 [-0.0092, +0.0047] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule kta | medsiglip-448-v2 | +0.0024 [-0.0102, +0.0146] tie | -0.0018 [-0.0122, +0.0100] tie | -0.0088 [-0.0210, +0.0028] not separated | -0.0038 [-0.0119, +0.0045] tie | -0.0030 [-0.0099, +0.0034] tie |
| q global minus svm_rbf_cv (bar) (post hoc) | rule kta | rad-dino | -0.0155 [-0.0288, -0.0013] not separated | +0.0029 [-0.0077, +0.0136] tie | -0.0050 [-0.0183, +0.0062] tie | -0.0013 [-0.0125, +0.0103] tie | -0.0047 [-0.0097, +0.0007] tie |
| q beta 1 minus balanced rbf | no rule | medsiglip-448-v2 | +0.0080 [-0.0039, +0.0218] not separated | -0.0049 [-0.0134, +0.0031] tie | -0.0041 [-0.0161, +0.0075] tie | -0.0048 [-0.0148, +0.0024] tie | -0.0015 [-0.0059, +0.0028] tie |
| q beta 1 minus balanced rbf | no rule | rad-dino | -0.0113 [-0.0189, -0.0024] tie | +0.0040 [-0.0047, +0.0134] tie | +0.0017 [-0.0081, +0.0112] tie | -0.0006 [-0.0150, +0.0160] tie | -0.0016 [-0.0078, +0.0052] tie |

## Issue 57: every row ahead or behind, any metric

| variant | metric | contrast | encoder | cell | mean difference | 95% interval | wins / losses | Holm p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| rule cv | f1 | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | all q | +0.0061 | [+0.0031, +0.0092] | 8 / 2 | 0.0156 | ahead |
| rule cv | f1 | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0095 | [-0.0167, -0.0035] | 1 / 9 | 0.0195 | behind |
| rule kta | f1 | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0145 | [-0.0229, -0.0057] | 2 / 8 | 0.0312 | behind |
| rule cv | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | all q | +0.0098 | [+0.0055, +0.0149] | 10 / 0 | 0.0039 | ahead |
| rule cv | auc | q per-feature minus q beta 1 | medsiglip-448-v2 | all q | +0.0086 | [+0.0044, +0.0136] | 9 / 1 | 0.0078 | ahead |
| rule cv | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | all q | +0.0116 | [+0.0066, +0.0171] | 9 / 1 | 0.0078 | ahead |
| rule cv | auc | q per-feature minus rbf per-feature, same rule | rad-dino | q11 | +0.0098 | [+0.0043, +0.0185] | 10 / 0 | 0.0156 | ahead |
| rule cv | auc | q per-feature minus rbf per-feature, same rule | rad-dino | all q | +0.0069 | [+0.0013, +0.0133] | 7 / 3 | 0.0488 | ahead |
| rule cv | auc | rbf per-feature minus balanced rbf | rad-dino | q11 | -0.0113 | [-0.0194, -0.0048] | 1 / 9 | 0.0469 | behind |
| rule cv | auc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0083 | [-0.0116, -0.0046] | 1 / 9 | 0.0117 | behind |
| rule cv | auc | q global minus balanced rbf | medsiglip-448-v2 | q8 | +0.0128 | [+0.0051, +0.0217] | 9 / 1 | 0.0312 | ahead |
| rule cv | auc | q global minus balanced rbf | medsiglip-448-v2 | q16 | +0.0116 | [+0.0053, +0.0193] | 9 / 1 | 0.0410 | ahead |
| rule cv | auc | q global minus balanced rbf | medsiglip-448-v2 | all q | +0.0118 | [+0.0070, +0.0180] | 10 / 0 | 0.0039 | ahead |
| rule kta | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | q4 | +0.0128 | [+0.0064, +0.0198] | 9 / 1 | 0.0312 | ahead |
| rule kta | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | q11 | +0.0088 | [+0.0050, +0.0129] | 9 / 1 | 0.0312 | ahead |
| rule kta | auc | q per-feature minus balanced rbf | medsiglip-448-v2 | all q | +0.0110 | [+0.0062, +0.0162] | 10 / 0 | 0.0039 | ahead |
| rule kta | auc | q per-feature minus q beta 1 | medsiglip-448-v2 | all q | +0.0098 | [+0.0042, +0.0154] | 9 / 1 | 0.0273 | ahead |
| rule kta | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | q11 | +0.0097 | [+0.0046, +0.0155] | 9 / 1 | 0.0410 | ahead |
| rule kta | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | q16 | +0.0133 | [+0.0083, +0.0186] | 10 / 0 | 0.0156 | ahead |
| rule kta | auc | q per-feature minus rbf per-feature, same rule | medsiglip-448-v2 | all q | +0.0095 | [+0.0055, +0.0134] | 9 / 1 | 0.0078 | ahead |
| rule kta | auc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0091 | [-0.0144, -0.0039] | 1 / 9 | 0.0234 | behind |
| rule kta | auc | q global minus balanced rbf | medsiglip-448-v2 | all q | +0.0081 | [+0.0048, +0.0114] | 9 / 1 | 0.0117 | ahead |
| rule kta | auc | q per-feature minus rbf global, same rule (post hoc) | medsiglip-448-v2 | q11 | +0.0088 | [+0.0050, +0.0129] | 9 / 1 | 0.0312 | ahead |
| no rule | auc | q beta 1 minus balanced rbf | medsiglip-448-v2 | q16 | -0.0034 | [-0.0048, -0.0020] | 0 / 10 | 0.0156 | behind |
| rule cv | acc | q per-feature minus q global, same rule | medsiglip-448-v2 | all q | -0.0053 | [-0.0095, -0.0018] | 1 / 8 | 0.0391 | behind |
| rule cv | acc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0080 | [-0.0119, -0.0042] | 1 / 9 | 0.0156 | behind |
| rule cv | acc | q per-feature minus svm_linear_bal (bar) | medsiglip-448-v2 | q11 | -0.0164 | [-0.0231, -0.0097] | 1 / 9 | 0.0469 | behind |
| rule cv | acc | q per-feature minus svm_linear_bal (bar) | medsiglip-448-v2 | all q | -0.0101 | [-0.0160, -0.0049] | 0 / 9 | 0.0078 | behind |
| rule cv | acc | q per-feature minus rbf global, same rule (post hoc) | medsiglip-448-v2 | all q | -0.0089 | [-0.0135, -0.0041] | 1 / 9 | 0.0195 | behind |
| rule kta | acc | q per-feature minus balanced rbf | rad-dino | all q | -0.0138 | [-0.0222, -0.0053] | 1 / 8 | 0.0391 | behind |
| rule kta | acc | q per-feature minus q global, same rule | rad-dino | all q | -0.0101 | [-0.0164, -0.0044] | 1 / 7 | 0.0312 | behind |
| rule kta | acc | q per-feature minus q beta 1 | rad-dino | q8 | -0.0156 | [-0.0240, -0.0076] | 1 / 9 | 0.0469 | behind |
| rule kta | acc | rbf per-feature minus balanced rbf | rad-dino | all q | -0.0126 | [-0.0202, -0.0052] | 2 / 8 | 0.0352 | behind |
| rule kta | acc | q per-feature minus svm_rbf_cv (bar) | rad-dino | all q | -0.0127 | [-0.0204, -0.0059] | 1 / 9 | 0.0117 | behind |
| rule kta | acc | q per-feature minus svm_linear_bal (bar) | rad-dino | all q | -0.0123 | [-0.0207, -0.0060] | 1 / 9 | 0.0078 | behind |
| rule kta | acc | q per-feature minus rbf global, same rule (post hoc) | rad-dino | all q | -0.0101 | [-0.0161, -0.0046] | 1 / 9 | 0.0195 | behind |
