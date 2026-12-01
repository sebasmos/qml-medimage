# Noise model v3 summary (train-only MinMax, post hoc)

Tasks: 60 of 60. Overall verdict comparison vs T: SAME (changed: 0/348).

## Reading N1 (test F1, 4,096 shots, psd)

| level     |   delta_mean_over_cells |   n_degraded |   n_improved |   n_unchanged_within_002 |   n_not_resolved |
|:----------|------------------------:|-------------:|-------------:|-------------------------:|-----------------:|
| base      |             -0.00121582 |            0 |            0 |                        6 |                0 |
| double    |             -0.0011183  |            0 |            0 |                        6 |                0 |
| half      |             -0.00227584 |            0 |            0 |                        6 |                0 |
| noiseless |             -0.0025154  |            0 |            0 |                        6 |                0 |

## Reading N2 (test F1, quantum minus tuned RBF)

| level     | mode   |   delta_mean_over_cells |   n_behind |   n_ahead |   n_no_diff |
|:----------|:-------|------------------------:|-----------:|----------:|------------:|
| base      | shots  |            -0.00060346  |          0 |         0 |           6 |
| double    | shots  |            -0.000505938 |          0 |         0 |           6 |
| half      | shots  |            -0.00166348  |          0 |         0 |           6 |
| noiseless | exp    |             0.000612358 |          0 |         0 |           6 |
| noiseless | shots  |            -0.00190304  |          0 |         0 |           6 |

## Reading N3 (kernel contraction, both encoders)

|   q | level   |   train_offdiag_mean_abs_diff |   train_diag_mean |   affine_slope |   affine_r2 |
|----:|:--------|------------------------------:|------------------:|---------------:|------------:|
|   4 | base    |                        0.0594 |            0.8671 |         0.8493 |      0.9999 |
|   4 | double  |                        0.1114 |            0.7519 |         0.7197 |      0.9996 |
|   4 | half    |                        0.0307 |            0.9312 |         0.9218 |      1      |
|   6 | base    |                        0.0729 |            0.8011 |         0.7903 |      0.9999 |
|   6 | double  |                        0.1322 |            0.6418 |         0.6234 |      0.9994 |
|   6 | half    |                        0.0383 |            0.8951 |         0.8892 |      1      |
|   8 | base    |                        0.0765 |            0.7401 |         0.735  |      0.9998 |
|   8 | double  |                        0.1345 |            0.5477 |         0.5395 |      0.9993 |
|   8 | half    |                        0.0409 |            0.8603 |         0.8575 |      1      |

