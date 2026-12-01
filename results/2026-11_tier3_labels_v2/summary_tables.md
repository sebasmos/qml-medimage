# Other labels on clean embeddings (balanced, C = 1; test F1 of the pre-specified minority class)

Seeds: 0 to 9 (10). Smallest attainable exact two-sided sign-flip p: 0.00195. Smallest attainable Holm-adjusted p: 0.0586 per cell (30 cells per comparator), 0.0391 for the 20 tests pooled over q.

Class balance (mean over cells and seeds; n_dropped_na is the largest per-seed count):

|                                    |   pos_frac |   n_rows |   test_pos |   n_dropped_na |
|:-----------------------------------|-----------:|---------:|-----------:|---------------:|
| ('medsiglip-448', 'age_ge65')      |      0.482 |   2370.7 |      114.6 |              1 |
| ('medsiglip-448', 'mortality')     |      0.051 |   2370.7 |       12.5 |              1 |
| ('medsiglip-448', 'race_nonwhite') |      0.328 |   2370.7 |       78.1 |              1 |
| ('medsiglip-448', 'sex_F')         |      0.497 |   2370.7 |      118.4 |              1 |
| ('medsiglip-448', 'view_PA')       |      0.407 |   2370.8 |       96.8 |              0 |
| ('rad-dino', 'age_ge65')           |      0.482 |   2370.6 |      114.5 |              0 |
| ('rad-dino', 'mortality')          |      0.051 |   2370.6 |       12.5 |              0 |
| ('rad-dino', 'race_nonwhite')      |      0.328 |   2370.6 |       78   |              0 |
| ('rad-dino', 'sex_F')              |      0.497 |   2370.6 |      118.3 |              0 |
| ('rad-dino', 'view_PA')            |      0.407 |   2370.6 |       96.8 |              0 |

# Level 2: per label and encoder, pooled over q (confirmatory, Holm over 20 tests)

| model         | label         | baseline   |   n_seeds |   delta_f1_mean |   ci_low_f1 |   ci_high_f1 |   seeds_delta_pos |   seeds_delta_neg |   p_signflip_two_sided |   p_holm_20 | verdict_holm20         |
|:--------------|:--------------|:-----------|----------:|----------------:|------------:|-------------:|------------------:|------------------:|-----------------------:|------------:|:-----------------------|
| medsiglip-448 | age_ge65      | linear_bal |        10 |          0.0047 |     -0.0019 |       0.0104 |                 8 |                 2 |                 0.1895 |      1      | no difference detected |
| medsiglip-448 | age_ge65      | rbf_bal    |        10 |         -0.0041 |     -0.0092 |       0.0012 |                 3 |                 7 |                 0.1758 |      1      | no difference detected |
| medsiglip-448 | mortality     | linear_bal |        10 |          0.0059 |     -0.0158 |       0.0261 |                 7 |                 3 |                 0.6094 |      1      | no difference detected |
| medsiglip-448 | mortality     | rbf_bal    |        10 |          0.0026 |     -0.0072 |       0.0146 |                 4 |                 6 |                 0.7227 |      1      | no difference detected |
| medsiglip-448 | race_nonwhite | linear_bal |        10 |         -0.0179 |     -0.0335 |      -0.0022 |                 3 |                 7 |                 0.0664 |      0.9297 | no difference detected |
| medsiglip-448 | race_nonwhite | rbf_bal    |        10 |          0.0006 |     -0.0074 |       0.0091 |                 4 |                 6 |                 0.9023 |      1      | no difference detected |
| medsiglip-448 | sex_F         | linear_bal |        10 |          0.0002 |     -0.0076 |       0.0073 |                 6 |                 4 |                 0.9531 |      1      | no difference detected |
| medsiglip-448 | sex_F         | rbf_bal    |        10 |          0.0003 |     -0.0021 |       0.0028 |                 5 |                 5 |                 0.8301 |      1      | no difference detected |
| medsiglip-448 | view_PA       | linear_bal |        10 |          0.0109 |      0.0074 |       0.0142 |                10 |                 0 |                 0.002  |      0.0391 | ahead                  |
| medsiglip-448 | view_PA       | rbf_bal    |        10 |          0.0002 |     -0.0028 |       0.0031 |                 6 |                 4 |                 0.877  |      1      | no difference detected |
| rad-dino      | age_ge65      | linear_bal |        10 |          0.0039 |     -0.0041 |       0.0131 |                 5 |                 5 |                 0.4512 |      1      | no difference detected |
| rad-dino      | age_ge65      | rbf_bal    |        10 |          0.0019 |     -0.0026 |       0.0061 |                 6 |                 4 |                 0.4512 |      1      | no difference detected |
| rad-dino      | mortality     | linear_bal |        10 |          0.0143 |      0.0052 |       0.0235 |                 8 |                 2 |                 0.0234 |      0.3984 | no difference detected |
| rad-dino      | mortality     | rbf_bal    |        10 |         -0.0037 |     -0.009  |       0.0021 |                 3 |                 7 |                 0.248  |      1      | no difference detected |
| rad-dino      | race_nonwhite | linear_bal |        10 |          0.0278 |      0.0092 |       0.0466 |                 8 |                 2 |                 0.0273 |      0.4375 | no difference detected |
| rad-dino      | race_nonwhite | rbf_bal    |        10 |         -0.0125 |     -0.0213 |      -0.0043 |                 3 |                 7 |                 0.0273 |      0.4375 | no difference detected |
| rad-dino      | sex_F         | linear_bal |        10 |          0.0066 |      0.0026 |       0.0112 |                 8 |                 2 |                 0.0137 |      0.2598 | no difference detected |
| rad-dino      | sex_F         | rbf_bal    |        10 |         -0.0012 |     -0.0051 |       0.003  |                 4 |                 6 |                 0.6016 |      1      | no difference detected |
| rad-dino      | view_PA       | linear_bal |        10 |          0.0023 |     -0.0014 |       0.0055 |                 8 |                 2 |                 0.2383 |      1      | no difference detected |
| rad-dino      | view_PA       | rbf_bal    |        10 |         -0.003  |     -0.0051 |      -0.0011 |                 2 |                 8 |                 0.0156 |      0.2812 | no difference detected |

Verdict counts: "{('linear_bal', 'no difference detected'): 9, ('linear_bal', 'ahead'): 1, ('rbf_bal', 'no difference detected'): 10}"

# Level 1: per cell (descriptive; Holm over the 30 cells of each comparator)

## medsiglip-448

|                       |   qsvm_bal |   linear_bal |   rbf_bal |   d_lin |   wins_lin |   p2_lin |   holm_lin |   d_rbf |   wins_rbf |   p2_rbf |   holm_rbf |   collapse_q |     s_Q |   s_RBF |   sQ_lt_sRBF |
|:----------------------|-----------:|-------------:|----------:|--------:|-----------:|---------:|-----------:|--------:|-----------:|---------:|-----------:|-------------:|--------:|--------:|-------------:|
| ('age_ge65', 4)       |     0.6891 |       0.6739 |    0.6968 |  0.0152 |          8 |   0.0137 |     0.3828 | -0.0077 |          3 |   0.0664 |     1      |            0 |  2.1524 |  2.4845 |           10 |
| ('age_ge65', 8)       |     0.7346 |       0.7281 |    0.7344 |  0.0065 |          6 |   0.2949 |     1      |  0.0002 |          3 |   0.9727 |     1      |            0 |  4.9334 |  5.3248 |           10 |
| ('age_ge65', 16)      |     0.7883 |       0.7959 |    0.793  | -0.0077 |          4 |   0.4551 |     1      | -0.0047 |          4 |   0.3691 |     1      |            0 |  9.98   |  9.3813 |            0 |
| ('mortality', 4)      |     0.2632 |       0.2784 |    0.2606 | -0.0152 |          2 |   0.0977 |     1      |  0.0026 |          6 |   0.5664 |     1      |            0 |  2.1678 |  3.6673 |           10 |
| ('mortality', 8)      |     0.2844 |       0.2815 |    0.2761 |  0.0028 |          5 |   0.7852 |     1      |  0.0083 |          5 |   0.5547 |     1      |            0 |  3.4675 |  4.2446 |           10 |
| ('mortality', 16)     |     0.3186 |       0.2886 |    0.3219 |  0.0301 |          6 |   0.3164 |     1      | -0.0033 |          5 |   0.7207 |     1      |            0 |  7.3729 |  4.7085 |            0 |
| ('race_nonwhite', 4)  |     0.4697 |       0.4934 |    0.4647 | -0.0238 |          2 |   0.0273 |     0.7109 |  0.0049 |          7 |   0.4746 |     1      |            0 |  1.1132 |  1.5161 |           10 |
| ('race_nonwhite', 8)  |     0.4913 |       0.4921 |    0.4916 | -0.0008 |          4 |   0.8945 |     1      | -0.0003 |          4 |   0.9727 |     1      |            0 |  2.3296 |  2.7075 |           10 |
| ('race_nonwhite', 16) |     0.4937 |       0.5228 |    0.4965 | -0.0291 |          3 |   0.0859 |     1      | -0.0028 |          4 |   0.6582 |     1      |            0 |  5.479  |  4.5469 |            0 |
| ('sex_F', 4)          |     0.6845 |       0.6799 |    0.6769 |  0.0046 |          6 |   0.5801 |     1      |  0.0075 |          9 |   0.0176 |     0.4746 |            0 |  2.9213 |  3.1076 |            9 |
| ('sex_F', 8)          |     0.9244 |       0.9242 |    0.9282 |  0.0002 |          5 |   0.9551 |     1      | -0.0038 |          1 |   0.0117 |     0.3398 |            0 | 11.8258 | 11.5333 |            1 |
| ('sex_F', 16)         |     0.9504 |       0.9546 |    0.9533 | -0.0042 |          3 |   0.25   |     1      | -0.0029 |          2 |   0.2344 |     1      |            0 | 17.5042 | 16.5826 |            0 |
| ('view_PA', 4)        |     0.7715 |       0.7689 |    0.775  |  0.0026 |          7 |   0.3398 |     1      | -0.0036 |          4 |   0.2852 |     1      |            0 |  3.684  |  5.0267 |           10 |
| ('view_PA', 8)        |     0.8696 |       0.8404 |    0.862  |  0.0292 |          9 |   0.0039 |     0.1172 |  0.0076 |          7 |   0.0391 |     0.9766 |            0 |  8.2233 |  9.2908 |           10 |
| ('view_PA', 16)       |     0.9736 |       0.9728 |    0.9768 |  0.0008 |          2 |   0.8125 |     1      | -0.0033 |          1 |   0.0234 |     0.6094 |            0 | 15.456  | 14.9797 |            0 |

## rad-dino

|                       |   qsvm_bal |   linear_bal |   rbf_bal |   d_lin |   wins_lin |   p2_lin |   holm_lin |   d_rbf |   wins_rbf |   p2_rbf |   holm_rbf |   collapse_q |     s_Q |   s_RBF |   sQ_lt_sRBF |
|:----------------------|-----------:|-------------:|----------:|--------:|-----------:|---------:|-----------:|--------:|-----------:|---------:|-----------:|-------------:|--------:|--------:|-------------:|
| ('age_ge65', 4)       |     0.6933 |       0.6967 |    0.6942 | -0.0034 |          4 |   0.5781 |     1      | -0.0009 |          5 |   0.8242 |     1      |            0 |  2.7261 |  2.892  |            7 |
| ('age_ge65', 8)       |     0.7271 |       0.7247 |    0.7239 |  0.0024 |          7 |   0.6797 |     1      |  0.0032 |          6 |   0.3008 |     1      |            0 |  4.7399 |  5.0936 |           10 |
| ('age_ge65', 16)      |     0.7659 |       0.7532 |    0.7627 |  0.0128 |          8 |   0.1699 |     1      |  0.0032 |          5 |   0.3691 |     1      |            0 |  8.5389 |  8.1635 |            0 |
| ('mortality', 4)      |     0.2247 |       0.2308 |    0.2335 | -0.0061 |          4 |   0.3086 |     1      | -0.0088 |          2 |   0.0391 |     0.9766 |            0 |  2.2096 |  3.8711 |           10 |
| ('mortality', 8)      |     0.2464 |       0.2283 |    0.2491 |  0.0181 |          7 |   0.0312 |     0.7812 | -0.0027 |          3 |   0.6133 |     1      |            0 |  3.204  |  3.9715 |            7 |
| ('mortality', 16)     |     0.2708 |       0.2397 |    0.2702 |  0.031  |          7 |   0.0234 |     0.6328 |  0.0005 |          5 |   0.8906 |     1      |            0 |  5.8661 |  4.1022 |            0 |
| ('race_nonwhite', 4)  |     0.4156 |       0.3907 |    0.4356 |  0.0248 |          6 |   0.2109 |     1      | -0.02   |          3 |   0.0605 |     1      |            0 |  0.9508 |  1.5006 |           10 |
| ('race_nonwhite', 8)  |     0.4492 |       0.4011 |    0.4638 |  0.0481 |          9 |   0.0039 |     0.1172 | -0.0146 |          3 |   0.0664 |     1      |            0 |  1.8714 |  2.1478 |            8 |
| ('race_nonwhite', 16) |     0.5053 |       0.4949 |    0.5081 |  0.0105 |          5 |   0.5859 |     1      | -0.0028 |          3 |   0.668  |     1      |            0 |  4.7145 |  3.9775 |            0 |
| ('sex_F', 4)          |     0.8007 |       0.7926 |    0.8068 |  0.0081 |          8 |   0.0312 |     0.7812 | -0.0061 |          2 |   0.1406 |     1      |            0 |  6.2757 |  6.3295 |            6 |
| ('sex_F', 8)          |     0.9141 |       0.9092 |    0.9137 |  0.0049 |          5 |   0.2363 |     1      |  0.0004 |          3 |   0.9375 |     1      |            0 | 11.5713 | 11.5289 |            5 |
| ('sex_F', 16)         |     0.9397 |       0.9329 |    0.9374 |  0.0068 |          6 |   0.0664 |     1      |  0.0023 |          6 |   0.3125 |     1      |            0 | 16.2627 | 15.4561 |            0 |
| ('view_PA', 4)        |     0.9369 |       0.9334 |    0.941  |  0.0034 |          6 |   0.2617 |     1      | -0.0041 |          0 |   0.0039 |     0.1172 |            0 |  5.4246 |  7.0442 |           10 |
| ('view_PA', 8)        |     0.9612 |       0.9596 |    0.9655 |  0.0016 |          5 |   0.5117 |     1      | -0.0042 |          1 |   0.0156 |     0.4375 |            0 |  8.1029 | 10.3012 |           10 |
| ('view_PA', 16)       |     0.9787 |       0.9768 |    0.9793 |  0.0019 |          5 |   0.6328 |     1      | -0.0006 |          4 |   0.7344 |     1      |            0 | 12.5233 | 13.8123 |           10 |

Cells with raw two-sided p below 0.05 (nominal, not multiplicity controlled): 14 of 60; cells with Holm-adjusted p below 0.05: 0.

| model         |   q | label         | baseline   |   delta_f1_mean |   qsvm_bal_wins |   qsvm_bal_losses |   p_signflip_two_sided |   p_holm_cells30 |
|:--------------|----:|:--------------|:-----------|----------------:|----------------:|------------------:|-----------------------:|-----------------:|
| medsiglip-448 |   4 | age_ge65      | linear_bal |          0.0152 |               8 |                 2 |                 0.0137 |           0.3828 |
| medsiglip-448 |   4 | race_nonwhite | linear_bal |         -0.0238 |               2 |                 8 |                 0.0273 |           0.7109 |
| medsiglip-448 |   4 | sex_F         | rbf_bal    |          0.0075 |               9 |                 1 |                 0.0176 |           0.4746 |
| medsiglip-448 |   8 | sex_F         | rbf_bal    |         -0.0038 |               1 |                 8 |                 0.0117 |           0.3398 |
| medsiglip-448 |   8 | view_PA       | linear_bal |          0.0292 |               9 |                 0 |                 0.0039 |           0.1172 |
| medsiglip-448 |   8 | view_PA       | rbf_bal    |          0.0076 |               7 |                 3 |                 0.0391 |           0.9766 |
| medsiglip-448 |  16 | view_PA       | rbf_bal    |         -0.0033 |               1 |                 7 |                 0.0234 |           0.6094 |
| rad-dino      |   4 | mortality     | rbf_bal    |         -0.0088 |               2 |                 7 |                 0.0391 |           0.9766 |
| rad-dino      |   4 | sex_F         | linear_bal |          0.0081 |               8 |                 2 |                 0.0312 |           0.7812 |
| rad-dino      |   4 | view_PA       | rbf_bal    |         -0.0041 |               0 |                 9 |                 0.0039 |           0.1172 |
| rad-dino      |   8 | mortality     | linear_bal |          0.0181 |               7 |                 2 |                 0.0312 |           0.7812 |
| rad-dino      |   8 | race_nonwhite | linear_bal |          0.0481 |               9 |                 1 |                 0.0039 |           0.1172 |
| rad-dino      |   8 | view_PA       | rbf_bal    |         -0.0042 |               1 |                 7 |                 0.0156 |           0.4375 |
| rad-dino      |  16 | mortality     | linear_bal |          0.031  |               7 |                 2 |                 0.0234 |           0.6328 |

# Reproduction check against results/2026-11_tier3_labels (seeds 0 to 4)

| group                                             |   n_rows_compared |   max_abs_diff_test_f1 |   mean_abs_diff_test_f1 |   n_identical_1e9 | same_file_name   | same_n_rows   | check   |
|:--------------------------------------------------|------------------:|-----------------------:|------------------------:|------------------:|:-----------------|:--------------|:--------|
| medsiglip-448 seed 0 (MedSigLIP in both folders)  |                45 |             0.00528929 |              0.00011754 |                44 | True             | True          |         |
| medsiglip-448 seeds 1 to 4 (old = generic SigLIP) |               180 |             0.422319   |              0.091341   |                 0 | True             | True          |         |
| rad-dino seeds 0 to 4 (same files)                |               225 |             0.0452542  |              0.00624725 |                68 | True             | True          | FAIL    |

# Change against the old table, per cell

Cells with a sign change of the mean delta: 15 of 60. Cells whose verdict changed: 0 of 60.

| model         |   q | label         | baseline   |   v1_n_seeds |   v1_delta_f1_mean |   v2_delta_f1_mean_seeds0to4 |   v2_delta_f1_mean |   v2_p_two_sided |   v2_p_holm_cells30 | sign_changed   | v2_nominal   |
|:--------------|----:|:--------------|:-----------|-------------:|-------------------:|-----------------------------:|-------------------:|-----------------:|--------------------:|:---------------|:-------------|
| medsiglip-448 |   4 | age_ge65      | linear_bal |            5 |             0.0227 |                       0.0163 |             0.0152 |           0.0137 |              0.3828 | False          | True         |
| medsiglip-448 |   4 | age_ge65      | rbf_bal    |            5 |            -0.011  |                      -0.0132 |            -0.0077 |           0.0664 |              1      | False          | False        |
| medsiglip-448 |   4 | mortality     | linear_bal |            5 |            -0.0191 |                      -0.028  |            -0.0152 |           0.0977 |              1      | False          | False        |
| medsiglip-448 |   4 | mortality     | rbf_bal    |            5 |             0.0131 |                      -0.0045 |             0.0026 |           0.5664 |              1      | False          | False        |
| medsiglip-448 |   4 | race_nonwhite | linear_bal |            5 |            -0.0249 |                      -0.0135 |            -0.0238 |           0.0273 |              0.7109 | False          | True         |
| medsiglip-448 |   4 | race_nonwhite | rbf_bal    |            5 |             0.0023 |                       0.0055 |             0.0049 |           0.4746 |              1      | False          | False        |
| medsiglip-448 |   4 | sex_F         | linear_bal |            5 |             0.0541 |                       0.0031 |             0.0046 |           0.5801 |              1      | False          | False        |
| medsiglip-448 |   4 | sex_F         | rbf_bal    |            5 |            -0.0004 |                       0.0053 |             0.0075 |           0.0176 |              0.4746 | True           | True         |
| medsiglip-448 |   4 | view_PA       | linear_bal |            5 |             0.0001 |                       0.0011 |             0.0026 |           0.3398 |              1      | False          | False        |
| medsiglip-448 |   4 | view_PA       | rbf_bal    |            5 |             0.0005 |                      -0.0117 |            -0.0036 |           0.2852 |              1      | True           | False        |
| medsiglip-448 |   8 | age_ge65      | linear_bal |            5 |             0.0187 |                       0.0173 |             0.0065 |           0.2949 |              1      | False          | False        |
| medsiglip-448 |   8 | age_ge65      | rbf_bal    |            5 |             0.0042 |                      -0.0014 |             0.0002 |           0.9727 |              1      | False          | False        |
| medsiglip-448 |   8 | mortality     | linear_bal |            5 |             0.0003 |                       0.0056 |             0.0028 |           0.7852 |              1      | False          | False        |
| medsiglip-448 |   8 | mortality     | rbf_bal    |            5 |            -0.0204 |                      -0.008  |             0.0083 |           0.5547 |              1      | True           | False        |
| medsiglip-448 |   8 | race_nonwhite | linear_bal |            5 |             0.0019 |                       0.0001 |            -0.0008 |           0.8945 |              1      | True           | False        |
| medsiglip-448 |   8 | race_nonwhite | rbf_bal    |            5 |             0.0021 |                       0.0038 |            -0.0003 |           0.9727 |              1      | True           | False        |
| medsiglip-448 |   8 | sex_F         | linear_bal |            5 |             0.0586 |                      -0.0071 |             0.0002 |           0.9551 |              1      | False          | False        |
| medsiglip-448 |   8 | sex_F         | rbf_bal    |            5 |            -0.0054 |                      -0.006  |            -0.0038 |           0.0117 |              0.3398 | False          | True         |
| medsiglip-448 |   8 | view_PA       | linear_bal |            5 |             0.0096 |                       0.0267 |             0.0292 |           0.0039 |              0.1172 | False          | True         |
| medsiglip-448 |   8 | view_PA       | rbf_bal    |            5 |             0.0034 |                       0.0055 |             0.0076 |           0.0391 |              0.9766 | False          | True         |
| medsiglip-448 |  16 | age_ge65      | linear_bal |            5 |            -0.026  |                      -0.0132 |            -0.0077 |           0.4551 |              1      | False          | False        |
| medsiglip-448 |  16 | age_ge65      | rbf_bal    |            5 |            -0.0171 |                      -0.007  |            -0.0047 |           0.3691 |              1      | False          | False        |
| medsiglip-448 |  16 | mortality     | linear_bal |            5 |            -0.0291 |                       0.0299 |             0.0301 |           0.3164 |              1      | True           | False        |
| medsiglip-448 |  16 | mortality     | rbf_bal    |            5 |            -0.0158 |                      -0.015  |            -0.0033 |           0.7207 |              1      | False          | False        |
| medsiglip-448 |  16 | race_nonwhite | linear_bal |            5 |            -0.0234 |                      -0.0241 |            -0.0291 |           0.0859 |              1      | False          | False        |
| medsiglip-448 |  16 | race_nonwhite | rbf_bal    |            5 |            -0.021  |                      -0.0096 |            -0.0028 |           0.6582 |              1      | False          | False        |
| medsiglip-448 |  16 | sex_F         | linear_bal |            5 |             0.0188 |                      -0.007  |            -0.0042 |           0.25   |              1      | True           | False        |
| medsiglip-448 |  16 | sex_F         | rbf_bal    |            5 |             0.0021 |                      -0.0008 |            -0.0029 |           0.2344 |              1      | True           | False        |
| medsiglip-448 |  16 | view_PA       | linear_bal |            5 |            -0.0074 |                       0.005  |             0.0008 |           0.8125 |              1      | True           | False        |
| medsiglip-448 |  16 | view_PA       | rbf_bal    |            5 |            -0.0012 |                      -0.0011 |            -0.0033 |           0.0234 |              0.6094 | False          | True         |
| rad-dino      |   4 | age_ge65      | linear_bal |            5 |            -0.0091 |                      -0.0063 |            -0.0034 |           0.5781 |              1      | False          | False        |
| rad-dino      |   4 | age_ge65      | rbf_bal    |            5 |            -0.0042 |                      -0.0049 |            -0.0009 |           0.8242 |              1      | False          | False        |
| rad-dino      |   4 | mortality     | linear_bal |            5 |            -0.0001 |                      -0.0063 |            -0.0061 |           0.3086 |              1      | False          | False        |
| rad-dino      |   4 | mortality     | rbf_bal    |            5 |            -0.009  |                      -0.0139 |            -0.0088 |           0.0391 |              0.9766 | False          | True         |
| rad-dino      |   4 | race_nonwhite | linear_bal |            5 |             0.0121 |                       0.0149 |             0.0248 |           0.2109 |              1      | False          | False        |
| rad-dino      |   4 | race_nonwhite | rbf_bal    |            5 |            -0.0245 |                      -0.0283 |            -0.02   |           0.0605 |              1      | False          | False        |
| rad-dino      |   4 | sex_F         | linear_bal |            5 |             0.0027 |                       0.0035 |             0.0081 |           0.0312 |              0.7812 | False          | True         |
| rad-dino      |   4 | sex_F         | rbf_bal    |            5 |            -0.0036 |                      -0.008  |            -0.0061 |           0.1406 |              1      | False          | False        |
| rad-dino      |   4 | view_PA       | linear_bal |            5 |             0.001  |                       0      |             0.0034 |           0.2617 |              1      | False          | False        |
| rad-dino      |   4 | view_PA       | rbf_bal    |            5 |            -0.005  |                      -0.004  |            -0.0041 |           0.0039 |              0.1172 | False          | True         |
| rad-dino      |   8 | age_ge65      | linear_bal |            5 |            -0.0118 |                      -0.0102 |             0.0024 |           0.6797 |              1      | True           | False        |
| rad-dino      |   8 | age_ge65      | rbf_bal    |            5 |             0.0011 |                       0.0003 |             0.0032 |           0.3008 |              1      | False          | False        |
| rad-dino      |   8 | mortality     | linear_bal |            5 |             0.026  |                       0.0236 |             0.0181 |           0.0312 |              0.7812 | False          | True         |
| rad-dino      |   8 | mortality     | rbf_bal    |            5 |            -0.0036 |                      -0.0099 |            -0.0027 |           0.6133 |              1      | False          | False        |
| rad-dino      |   8 | race_nonwhite | linear_bal |            5 |             0.0416 |                       0.0543 |             0.0481 |           0.0039 |              0.1172 | False          | True         |
| rad-dino      |   8 | race_nonwhite | rbf_bal    |            5 |            -0.012  |                      -0.0049 |            -0.0146 |           0.0664 |              1      | False          | False        |
| rad-dino      |   8 | sex_F         | linear_bal |            5 |             0.0008 |                       0.006  |             0.0049 |           0.2363 |              1      | False          | False        |
| rad-dino      |   8 | sex_F         | rbf_bal    |            5 |             0.0064 |                       0.0042 |             0.0004 |           0.9375 |              1      | False          | False        |
| rad-dino      |   8 | view_PA       | linear_bal |            5 |             0.006  |                       0.0029 |             0.0016 |           0.5117 |              1      | False          | False        |
| rad-dino      |   8 | view_PA       | rbf_bal    |            5 |            -0.0032 |                      -0.0041 |            -0.0042 |           0.0156 |              0.4375 | False          | True         |
| rad-dino      |  16 | age_ge65      | linear_bal |            5 |             0      |                       0.0108 |             0.0128 |           0.1699 |              1      | False          | False        |
| rad-dino      |  16 | age_ge65      | rbf_bal    |            5 |            -0.0073 |                      -0.0009 |             0.0032 |           0.3691 |              1      | True           | False        |
| rad-dino      |  16 | mortality     | linear_bal |            5 |             0.0512 |                       0.0342 |             0.031  |           0.0234 |              0.6328 | False          | True         |
| rad-dino      |  16 | mortality     | rbf_bal    |            5 |            -0.0016 |                       0.0009 |             0.0005 |           0.8906 |              1      | True           | False        |
| rad-dino      |  16 | race_nonwhite | linear_bal |            5 |             0.0117 |                       0.0244 |             0.0105 |           0.5859 |              1      | False          | False        |
| rad-dino      |  16 | race_nonwhite | rbf_bal    |            5 |             0.001  |                      -0.0002 |            -0.0028 |           0.668  |              1      | True           | False        |
| rad-dino      |  16 | sex_F         | linear_bal |            5 |             0.0109 |                       0.0075 |             0.0068 |           0.0664 |              1      | False          | False        |
| rad-dino      |  16 | sex_F         | rbf_bal    |            5 |            -0      |                       0.0038 |             0.0023 |           0.3125 |              1      | True           | False        |
| rad-dino      |  16 | view_PA       | linear_bal |            5 |            -0.0021 |                       0.004  |             0.0019 |           0.6328 |              1      | True           | False        |
| rad-dino      |  16 | view_PA       | rbf_bal    |            5 |            -0.0009 |                       0.0031 |            -0.0006 |           0.7344 |              1      | False          | False        |

