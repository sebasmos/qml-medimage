# Stage 2: projected and fidelity kernels at q = 64, 128, 256 (issue #60)

Mean minority-class F1 over 10 seeds; bar = best classical method per cell by mean F1. Paired sign-flip p (two-sided), Holm within each contrast type.

## Concentration and geometry of the training Gram (mean over seeds)

| model | q | kernel | off_mean | off_std | frac_below_1e-3 | eff_rank | cka | g_rbf_to_k | g_k_to_rbf |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 64 | fid_b1 | 0.0016 | 0.0046 | 0.7044 | 1868.7404 | 0.0302 | 0.359 | 3.887 |
| medsiglip-448-v2 | 64 | fid_rule | 0.1523 | 0.0696 | 0.0 | 438.5649 | 0.0563 | 0.9527 | 1.0551 |
| medsiglip-448-v2 | 64 | pqk_b1_med | 0.3732 | 0.0781 | 0.0 | 88.3158 | 0.0566 | 1.5958 | 0.8199 |
| medsiglip-448-v2 | 64 | pqk_rule_med | 0.3709 | 0.0957 | 0.0 | 77.4214 | 0.0623 | 1.6008 | 0.81 |
| medsiglip-448-v2 | 64 | rbf_g1 | 0.1791 | 0.0716 | 0.0 | 362.2531 | 0.0495 | nan | nan |
| medsiglip-448-v2 | 128 | fid_b1 | 0.0 | 0.0002 | 0.9973 | 1896.0399 | 0.0231 | 0.234 | 4.3166 |
| medsiglip-448-v2 | 128 | fid_rule | 0.1789 | 0.0675 | 0.0 | 457.8902 | 0.0482 | 0.9605 | 0.9962 |
| medsiglip-448-v2 | 128 | pqk_b1_med | 0.3709 | 0.0698 | 0.0 | 118.748 | 0.0507 | 1.5603 | 0.8115 |
| medsiglip-448-v2 | 128 | pqk_rule_med | 0.3706 | 0.0853 | 0.0 | 103.4172 | 0.0585 | 1.539 | 0.8061 |
| medsiglip-448-v2 | 128 | rbf_g1 | 0.1869 | 0.0678 | 0.0 | 438.8816 | 0.0425 | nan | nan |
| medsiglip-448-v2 | 256 | fid_b1 | 0.0 | 0.0 | 1.0 | 1896.1 | 0.023 | 0.2285 | 4.2549 |
| medsiglip-448-v2 | 256 | fid_rule | 0.1874 | 0.0639 | 0.0 | 521.0216 | 0.0407 | 0.9929 | 0.9592 |
| medsiglip-448-v2 | 256 | pqk_b1_med | 0.369 | 0.064 | 0.0 | 150.0568 | 0.0441 | 1.5719 | 0.7971 |
| medsiglip-448-v2 | 256 | pqk_rule_med | 0.3692 | 0.0772 | 0.0 | 134.1329 | 0.0527 | 1.5095 | 0.7892 |
| medsiglip-448-v2 | 256 | rbf_g1 | 0.1807 | 0.0626 | 0.0 | 551.4287 | 0.0367 | nan | nan |
| rad-dino | 64 | fid_b1 | 0.002 | 0.0043 | 0.5802 | 1868.2452 | 0.0273 | 0.3636 | 4.3613 |
| rad-dino | 64 | fid_rule | 0.1731 | 0.0663 | 0.0003 | 377.285 | 0.042 | 0.8902 | 1.1408 |
| rad-dino | 64 | pqk_b1_med | 0.3701 | 0.069 | 0.0 | 94.0528 | 0.0487 | 1.3575 | 0.8842 |
| rad-dino | 64 | pqk_rule_med | 0.369 | 0.0827 | 0.0 | 83.7744 | 0.0525 | 1.3956 | 0.8673 |
| rad-dino | 64 | rbf_g1 | 0.2355 | 0.0731 | 0.0 | 234.1452 | 0.036 | nan | nan |
| rad-dino | 128 | fid_b1 | 0.0 | 0.0006 | 0.9991 | 1895.2944 | 0.023 | 0.2943 | 4.633 |
| rad-dino | 128 | fid_rule | 0.1837 | 0.0574 | 0.0 | 450.3087 | 0.0377 | 0.9021 | 1.066 |
| rad-dino | 128 | pqk_b1_med | 0.368 | 0.0572 | 0.0 | 125.4243 | 0.0442 | 1.3714 | 0.8423 |
| rad-dino | 128 | pqk_rule_med | 0.3676 | 0.0689 | 0.0 | 111.1082 | 0.0489 | 1.3473 | 0.8302 |
| rad-dino | 128 | rbf_g1 | 0.2197 | 0.0616 | 0.0 | 343.4958 | 0.0331 | nan | nan |
| rad-dino | 256 | fid_b1 | 0.0 | 0.0001 | 1.0 | 1895.9808 | 0.023 | 0.2342 | 4.367 |
| rad-dino | 256 | fid_rule | 0.1816 | 0.0529 | 0.0 | 553.8381 | 0.0328 | 0.9464 | 1.0061 |
| rad-dino | 256 | pqk_b1_med | 0.3671 | 0.0524 | 0.0 | 156.0253 | 0.0379 | 1.4594 | 0.8021 |
| rad-dino | 256 | pqk_rule_med | 0.3666 | 0.0625 | 0.0 | 141.1583 | 0.0427 | 1.4067 | 0.7956 |
| rad-dino | 256 | rbf_g1 | 0.1938 | 0.0547 | 0.0 | 507.9884 | 0.0298 | nan | nan |

## medsiglip-448-v2, q = 64 (bar: linear, 0.573)

| method | mean F1 | delta vs bar | Holm p | delta vs fid_rule (projected only) |
|---|---|---|---|---|
| linear | 0.573 |  |  |  |
| C7_cv_select | 0.568 |  |  |  |
| rbf_cv | 0.568 |  |  |  |
| H7_cka_select | 0.564 | -0.009 | 1.000 |  |
| pqk_rule_med | 0.564 | -0.009 | 1.000 | +0.011 |
| C7_avg | 0.563 |  |  |  |
| H7_cv_select | 0.563 | -0.010 | 0.672 |  |
| pqk_rule_cv | 0.560 | -0.013 | 1.000 | +0.007 |
| rbf_scale | 0.559 |  |  |  |
| C7_cka_select | 0.559 |  |  |  |
| fid_rule | 0.553 | -0.020 | 1.000 |  |
| H7_avg | 0.548 | -0.025 | 1.000 |  |
| pqk_b1_med | 0.548 | -0.025 | 1.000 | -0.005 |
| pqk_b1_cv | 0.542 | -0.030 | 1.000 | -0.010 |
| fid_b1 | 0.338 | -0.235 | 0.105 |  |

## medsiglip-448-v2, q = 128 (bar: rbf_cv, 0.571)

| method | mean F1 | delta vs bar | Holm p | delta vs fid_rule (projected only) |
|---|---|---|---|---|
| rbf_cv | 0.571 |  |  |  |
| C7_cv_select | 0.570 |  |  |  |
| linear | 0.560 |  |  |  |
| pqk_rule_cv | 0.560 | -0.011 | 1.000 | +0.008 |
| H7_cv_select | 0.560 | -0.011 | 0.672 |  |
| C7_avg | 0.559 |  |  |  |
| H7_cka_select | 0.554 | -0.017 | 0.275 |  |
| pqk_rule_med | 0.554 | -0.017 | 0.275 | +0.002 |
| fid_rule | 0.552 | -0.019 | 0.990 |  |
| C7_cka_select | 0.551 |  |  |  |
| rbf_scale | 0.551 |  |  |  |
| pqk_b1_med | 0.547 | -0.024 | 1.000 | -0.005 |
| pqk_b1_cv | 0.542 | -0.029 | 1.000 | -0.010 |
| H7_avg | 0.541 | -0.030 | 0.516 |  |
| fid_b1 | 0.000 | -0.571 | 0.105 |  |

## medsiglip-448-v2, q = 256 (bar: C7_cv_select, 0.567)

| method | mean F1 | delta vs bar | Holm p | delta vs fid_rule (projected only) |
|---|---|---|---|---|
| C7_cv_select | 0.567 |  |  |  |
| rbf_cv | 0.565 |  |  |  |
| H7_cv_select | 0.563 | -0.004 | 1.000 |  |
| pqk_rule_cv | 0.562 | -0.005 | 1.000 | +0.028 |
| C7_avg | 0.558 |  |  |  |
| H7_cka_select | 0.553 | -0.013 | 1.000 |  |
| pqk_rule_med | 0.553 | -0.013 | 1.000 | +0.019 |
| linear | 0.553 |  |  |  |
| pqk_b1_cv | 0.543 | -0.023 | 1.000 | +0.009 |
| C7_cka_select | 0.536 |  |  |  |
| rbf_scale | 0.536 |  |  |  |
| pqk_b1_med | 0.535 | -0.031 | 0.188 | +0.001 |
| fid_rule | 0.534 | -0.033 | 0.275 |  |
| H7_avg | 0.533 | -0.034 | 0.721 |  |
| fid_b1 | 0.000 | -0.567 | 0.105 |  |

## rad-dino, q = 64 (bar: C7_avg, 0.575)

| method | mean F1 | delta vs bar | Holm p | delta vs fid_rule (projected only) |
|---|---|---|---|---|
| C7_avg | 0.575 |  |  |  |
| fid_rule | 0.575 | -0.000 | 1.000 |  |
| rbf_scale | 0.575 |  |  |  |
| linear | 0.575 |  |  |  |
| rbf_cv | 0.574 |  |  |  |
| pqk_rule_cv | 0.573 | -0.002 | 1.000 | -0.002 |
| H7_avg | 0.571 | -0.004 | 1.000 |  |
| C7_cv_select | 0.571 |  |  |  |
| C7_cka_select | 0.570 |  |  |  |
| H7_cka_select | 0.570 | -0.005 | 1.000 |  |
| pqk_rule_med | 0.570 | -0.005 | 1.000 | -0.005 |
| H7_cv_select | 0.569 | -0.007 | 1.000 |  |
| pqk_b1_med | 0.564 | -0.011 | 1.000 | -0.011 |
| pqk_b1_cv | 0.563 | -0.012 | 1.000 | -0.012 |
| fid_b1 | 0.368 | -0.207 | 0.105 |  |

## rad-dino, q = 128 (bar: rbf_cv, 0.569)

| method | mean F1 | delta vs bar | Holm p | delta vs fid_rule (projected only) |
|---|---|---|---|---|
| H7_cv_select | 0.576 | +0.007 | 1.000 |  |
| rbf_cv | 0.569 |  |  |  |
| pqk_rule_cv | 0.569 | -0.000 | 1.000 | +0.015 |
| C7_cv_select | 0.567 |  |  |  |
| pqk_rule_med | 0.567 | -0.002 | 1.000 | +0.013 |
| H7_cka_select | 0.567 | -0.002 | 1.000 |  |
| C7_avg | 0.565 |  |  |  |
| pqk_b1_cv | 0.561 | -0.008 | 1.000 | +0.007 |
| H7_avg | 0.559 | -0.010 | 1.000 |  |
| rbf_scale | 0.558 |  |  |  |
| C7_cka_select | 0.558 |  |  |  |
| linear | 0.558 |  |  |  |
| pqk_b1_med | 0.556 | -0.013 | 1.000 | +0.002 |
| fid_rule | 0.554 | -0.015 | 0.938 |  |
| fid_b1 | 0.003 | -0.566 | 0.105 |  |

## rad-dino, q = 256 (bar: C7_cv_select, 0.557)

| method | mean F1 | delta vs bar | Holm p | delta vs fid_rule (projected only) |
|---|---|---|---|---|
| C7_cv_select | 0.557 |  |  |  |
| H7_cv_select | 0.556 | -0.001 | 1.000 |  |
| pqk_rule_cv | 0.554 | -0.003 | 1.000 | +0.012 |
| pqk_b1_cv | 0.551 | -0.006 | 1.000 | +0.010 |
| rbf_cv | 0.551 |  |  |  |
| pqk_rule_med | 0.550 | -0.007 | 1.000 | +0.009 |
| H7_cka_select | 0.550 | -0.007 | 1.000 |  |
| pqk_b1_med | 0.549 | -0.008 | 1.000 | +0.007 |
| linear | 0.548 |  |  |  |
| C7_avg | 0.545 |  |  |  |
| fid_rule | 0.542 | -0.015 | 1.000 |  |
| C7_cka_select | 0.541 |  |  |  |
| rbf_scale | 0.541 |  |  |  |
| H7_avg | 0.535 | -0.022 | 1.000 |  |
| fid_b1 | 0.000 | -0.557 | 0.105 |  |
