# Other labels on clean embeddings, train-only MinMax scaling (balanced, C = 1; test F1 of the pre-specified positive class)

Seeds: 0 to 9 (10). Smallest attainable exact two-sided sign-flip p: 0.00195. Smallest attainable Holm-adjusted p: 0.0586 per cell (30 cells per comparator), 0.0391 for the 20 tests pooled over q.

## Level 2: per label and encoder, pooled over q (confirmatory, Holm over 20 tests)

| model         | label         | baseline   |   n_seeds |   delta_f1_mean |   ci_low_f1 |   ci_high_f1 |   seeds_delta_pos |   seeds_delta_neg |   p_signflip_two_sided |   p_holm_20 | verdict_holm20         |
|:--------------|:--------------|:-----------|----------:|----------------:|------------:|-------------:|------------------:|------------------:|-----------------------:|------------:|:-----------------------|
| medsiglip-448 | age_ge65      | linear_bal |        10 |          0.0043 |     -0.0023 |       0.0101 |                 7 |                 3 |                 0.2422 |      1      | no difference detected |
| medsiglip-448 | age_ge65      | rbf_bal    |        10 |         -0.0043 |     -0.0087 |       0.0003 |                 3 |                 7 |                 0.1211 |      1      | no difference detected |
| medsiglip-448 | mortality     | linear_bal |        10 |          0.005  |     -0.0167 |       0.0254 |                 6 |                 4 |                 0.6602 |      1      | no difference detected |
| medsiglip-448 | mortality     | rbf_bal    |        10 |          0.003  |     -0.0074 |       0.0149 |                 5 |                 5 |                 0.6738 |      1      | no difference detected |
| medsiglip-448 | race_nonwhite | linear_bal |        10 |         -0.0185 |     -0.0342 |      -0.0025 |                 3 |                 7 |                 0.0645 |      0.9023 | no difference detected |
| medsiglip-448 | race_nonwhite | rbf_bal    |        10 |          0.0015 |     -0.0058 |       0.0094 |                 4 |                 6 |                 0.7266 |      1      | no difference detected |
| medsiglip-448 | sex_F         | linear_bal |        10 |         -0.0002 |     -0.0079 |       0.0069 |                 6 |                 4 |                 0.9648 |      1      | no difference detected |
| medsiglip-448 | sex_F         | rbf_bal    |        10 |          0.0002 |     -0.0028 |       0.0033 |                 5 |                 5 |                 0.9316 |      1      | no difference detected |
| medsiglip-448 | view_PA       | linear_bal |        10 |          0.0105 |      0.0071 |       0.0139 |                10 |                 0 |                 0.002  |      0.0391 | ahead                  |
| medsiglip-448 | view_PA       | rbf_bal    |        10 |         -0.0005 |     -0.0036 |       0.0024 |                 5 |                 5 |                 0.7715 |      1      | no difference detected |
| rad-dino      | age_ge65      | linear_bal |        10 |          0.0041 |     -0.0041 |       0.0132 |                 6 |                 4 |                 0.4316 |      1      | no difference detected |
| rad-dino      | age_ge65      | rbf_bal    |        10 |          0.0009 |     -0.0032 |       0.0049 |                 6 |                 4 |                 0.6719 |      1      | no difference detected |
| rad-dino      | mortality     | linear_bal |        10 |          0.0148 |      0.0053 |       0.0242 |                 8 |                 2 |                 0.0234 |      0.3984 | no difference detected |
| rad-dino      | mortality     | rbf_bal    |        10 |         -0.0012 |     -0.006  |       0.0037 |                 4 |                 6 |                 0.6543 |      1      | no difference detected |
| rad-dino      | race_nonwhite | linear_bal |        10 |          0.0282 |      0.0097 |       0.0468 |                 8 |                 2 |                 0.0254 |      0.4062 | no difference detected |
| rad-dino      | race_nonwhite | rbf_bal    |        10 |         -0.0129 |     -0.0221 |      -0.0042 |                 3 |                 7 |                 0.0332 |      0.498  | no difference detected |
| rad-dino      | sex_F         | linear_bal |        10 |          0.0066 |      0.0026 |       0.0112 |                 8 |                 2 |                 0.0137 |      0.2598 | no difference detected |
| rad-dino      | sex_F         | rbf_bal    |        10 |         -0.0015 |     -0.0054 |       0.0028 |                 4 |                 6 |                 0.5137 |      1      | no difference detected |
| rad-dino      | view_PA       | linear_bal |        10 |          0.0022 |     -0.0015 |       0.0054 |                 8 |                 2 |                 0.2656 |      1      | no difference detected |
| rad-dino      | view_PA       | rbf_bal    |        10 |         -0.0026 |     -0.0042 |      -0.0011 |                 2 |                 8 |                 0.0156 |      0.2812 | no difference detected |

