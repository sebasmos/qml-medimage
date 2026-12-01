# L56c summary: is the projected-kernel lead tied to the supervised projection or to the bounded feature map (reading of RUNBOOK row L56c)

Arm A random orthogonal: 200 of 200 runs; complete and finite: True; |mean(inner-CV AUC minus test AUC)| at most 0.05 in every cell for rbf_cv and pqk_cv: True.
Arm B PCA nested: 200 of 200 runs; complete and finite: True; |mean(inner-CV AUC minus test AUC)| at most 0.05 in every cell for rbf_cv and pqk_cv: True.

**Reading: the lead is tied to the supervised projection.** A_rand = 0 of 6 cells of arm A with the 90 percent clustered interval of pqk_cv minus rbf_cv entirely above 0. Reported only: arm B 0 of 6, arm C (stored L56b fair) 5 of 6.

| arm | encoder | cell | contrast | seeds | mean | 90% clustered interval | class |
|---|---|---|---|---|---|---|---|
| rand | medsiglip-448-v2 | q128 | HB_alignf minus C7t_alignf | 20 | +0.0012 | [+0.0005, +0.0018] | above 0 |
| rand | medsiglip-448-v2 | q128 | fid_cv minus rbf_cv | 20 | -0.0018 | [-0.0034, -0.0002] | below 0 |
| rand | medsiglip-448-v2 | q128 | pqk_cv minus rbf_cv | 20 | -0.0008 | [-0.0022, +0.0006] | contains 0 |
| rand | medsiglip-448-v2 | q64 | HB_alignf minus C7t_alignf | 20 | -0.0006 | [-0.0014, +0.0003] | contains 0 |
| rand | medsiglip-448-v2 | q64 | fid_cv minus rbf_cv | 20 | -0.0011 | [-0.0027, +0.0004] | contains 0 |
| rand | medsiglip-448-v2 | q64 | pqk_cv minus rbf_cv | 20 | -0.0002 | [-0.0016, +0.0012] | contains 0 |
| rand | medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | -0.0007 | [-0.0036, +0.0020] | contains 0 |
| rand | medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0022 | [-0.0041, -0.0005] | below 0 |
| rand | medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0017 | [-0.0043, +0.0007] | contains 0 |
| rand | rad-dino | q128 | HB_alignf minus C7t_alignf | 20 | -0.0001 | [-0.0013, +0.0010] | contains 0 |
| rand | rad-dino | q128 | fid_cv minus rbf_cv | 20 | +0.0004 | [-0.0008, +0.0016] | contains 0 |
| rand | rad-dino | q128 | pqk_cv minus rbf_cv | 20 | -0.0029 | [-0.0051, -0.0006] | below 0 |
| rand | rad-dino | q64 | HB_alignf minus C7t_alignf | 20 | -0.0002 | [-0.0021, +0.0018] | contains 0 |
| rand | rad-dino | q64 | fid_cv minus rbf_cv | 20 | -0.0036 | [-0.0068, -0.0002] | below 0 |
| rand | rad-dino | q64 | pqk_cv minus rbf_cv | 20 | -0.0066 | [-0.0106, -0.0025] | below 0 |
| rand | rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0006 | [-0.0042, +0.0060] | contains 0 |
| rand | rad-dino | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0008 | [-0.0045, +0.0029] | contains 0 |
| rand | rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0028 | [-0.0074, +0.0016] | contains 0 |
| pca | medsiglip-448-v2 | q128 | HB_alignf minus C7t_alignf | 20 | +0.0018 | [-0.0006, +0.0042] | contains 0 |
| pca | medsiglip-448-v2 | q128 | fid_cv minus rbf_cv | 20 | -0.0007 | [-0.0027, +0.0014] | contains 0 |
| pca | medsiglip-448-v2 | q128 | pqk_cv minus rbf_cv | 20 | +0.0006 | [-0.0022, +0.0033] | contains 0 |
| pca | medsiglip-448-v2 | q64 | HB_alignf minus C7t_alignf | 20 | +0.0034 | [+0.0006, +0.0060] | above 0 |
| pca | medsiglip-448-v2 | q64 | fid_cv minus rbf_cv | 20 | -0.0002 | [-0.0020, +0.0015] | contains 0 |
| pca | medsiglip-448-v2 | q64 | pqk_cv minus rbf_cv | 20 | +0.0010 | [-0.0013, +0.0034] | contains 0 |
| pca | medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0008 | [-0.0017, +0.0033] | contains 0 |
| pca | medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0002 | [-0.0012, +0.0009] | contains 0 |
| pca | medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0028 | [-0.0047, -0.0010] | below 0 |
| pca | rad-dino | q128 | HB_alignf minus C7t_alignf | 20 | +0.0022 | [-0.0003, +0.0047] | contains 0 |
| pca | rad-dino | q128 | fid_cv minus rbf_cv | 20 | +0.0008 | [-0.0006, +0.0022] | contains 0 |
| pca | rad-dino | q128 | pqk_cv minus rbf_cv | 20 | +0.0008 | [-0.0015, +0.0032] | contains 0 |
| pca | rad-dino | q64 | HB_alignf minus C7t_alignf | 20 | -0.0000 | [-0.0029, +0.0028] | contains 0 |
| pca | rad-dino | q64 | fid_cv minus rbf_cv | 20 | -0.0019 | [-0.0042, +0.0003] | contains 0 |
| pca | rad-dino | q64 | pqk_cv minus rbf_cv | 20 | -0.0003 | [-0.0025, +0.0020] | contains 0 |
| pca | rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0032 | [+0.0006, +0.0058] | above 0 |
| pca | rad-dino | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0006 | [-0.0018, +0.0005] | contains 0 |
| pca | rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0026 | [-0.0048, -0.0004] | below 0 |
| pls | medsiglip-448-v2 | q128 | HB_alignf minus C7t_alignf | 20 | +0.0069 | [+0.0052, +0.0086] | above 0 |
| pls | medsiglip-448-v2 | q128 | fid_cv minus rbf_cv | 20 | +0.0129 | [+0.0063, +0.0195] | above 0 |
| pls | medsiglip-448-v2 | q128 | pqk_cv minus rbf_cv | 20 | +0.0178 | [+0.0104, +0.0248] | above 0 |
| pls | medsiglip-448-v2 | q64 | HB_alignf minus C7t_alignf | 20 | +0.0076 | [+0.0055, +0.0096] | above 0 |
| pls | medsiglip-448-v2 | q64 | fid_cv minus rbf_cv | 20 | +0.0162 | [+0.0111, +0.0213] | above 0 |
| pls | medsiglip-448-v2 | q64 | pqk_cv minus rbf_cv | 20 | +0.0170 | [+0.0096, +0.0242] | above 0 |
| pls | medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0132 | [+0.0103, +0.0163] | above 0 |
| pls | medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0020 | [-0.0035, -0.0004] | below 0 |
| pls | medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0034 | [-0.0055, -0.0013] | below 0 |
| pls | rad-dino | q128 | HB_alignf minus C7t_alignf | 20 | +0.0260 | [+0.0227, +0.0294] | above 0 |
| pls | rad-dino | q128 | fid_cv minus rbf_cv | 20 | +0.0256 | [+0.0201, +0.0312] | above 0 |
| pls | rad-dino | q128 | pqk_cv minus rbf_cv | 20 | +0.0470 | [+0.0388, +0.0553] | above 0 |
| pls | rad-dino | q64 | HB_alignf minus C7t_alignf | 20 | +0.0184 | [+0.0156, +0.0212] | above 0 |
| pls | rad-dino | q64 | fid_cv minus rbf_cv | 20 | +0.0199 | [+0.0159, +0.0241] | above 0 |
| pls | rad-dino | q64 | pqk_cv minus rbf_cv | 20 | +0.0385 | [+0.0313, +0.0457] | above 0 |
| pls | rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0246 | [+0.0219, +0.0273] | above 0 |
| pls | rad-dino | small(4,8,12) | fid_cv minus rbf_cv | 20 | +0.0228 | [+0.0196, +0.0260] | above 0 |
| pls | rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | 20 | +0.0315 | [+0.0249, +0.0384] | above 0 |

Share of test rows with any feature outside [-1, 1] after the MinMax step fitted on the training rows (final fit; mean over runs of the cell), and share of test entries outside:

| arm | encoder | cell | runs | rows outside | entries outside |
|---|---|---|---|---|---|
| rand | medsiglip-448-v2 | small(4,8,12) | 60 | 0.008 | 0.0011 |
| rand | medsiglip-448-v2 | q64 | 20 | 0.063 | 0.0011 |
| rand | medsiglip-448-v2 | q128 | 20 | 0.120 | 0.0011 |
| rand | rad-dino | small(4,8,12) | 60 | 0.009 | 0.0012 |
| rand | rad-dino | q64 | 20 | 0.059 | 0.0012 |
| rand | rad-dino | q128 | 20 | 0.109 | 0.0011 |
| pca | medsiglip-448-v2 | small(4,8,12) | 60 | 0.006 | 0.0008 |
| pca | medsiglip-448-v2 | q64 | 20 | 0.053 | 0.0009 |
| pca | medsiglip-448-v2 | q128 | 20 | 0.101 | 0.0009 |
| pca | rad-dino | small(4,8,12) | 60 | 0.003 | 0.0004 |
| pca | rad-dino | q64 | 20 | 0.020 | 0.0004 |
| pca | rad-dino | q128 | 20 | 0.034 | 0.0004 |
| pls | medsiglip-448-v2 | small(4,8,12) | 60 | 0.008 | 0.0010 |
| pls | medsiglip-448-v2 | q64 | 20 | 0.080 | 0.0014 |
| pls | medsiglip-448-v2 | q128 | 20 | 0.179 | 0.0018 |
| pls | rad-dino | small(4,8,12) | 60 | 0.009 | 0.0012 |
| pls | rad-dino | q64 | 20 | 0.108 | 0.0022 |
| pls | rad-dino | q128 | 20 | 0.233 | 0.0028 |

Mean test AUC (tuned C) per arm and cell, the best classical PCA number of the cell (stored parts_b rows; method in brackets), and whether any quantum number (pqk_cv or fid_cv) exceeds it:

| arm | encoder | cell | pqk_cv | rbf_cv | fid_cv | best classical PCA | quantum exceeds it |
|---|---|---|---|---|---|---|---|
| rand | medsiglip-448-v2 | small(4,8,12) | 0.6536 | 0.6553 | 0.6531 | 0.7601 (lr_full) | no |
| rand | medsiglip-448-v2 | q64 | 0.7446 | 0.7448 | 0.7436 | 0.7601 (lr_full) | no |
| rand | medsiglip-448-v2 | q128 | 0.7504 | 0.7512 | 0.7494 | 0.7601 (lr_full) | no |
| rand | rad-dino | small(4,8,12) | 0.5637 | 0.5665 | 0.5657 | 0.7540 (lr_full) | no |
| rand | rad-dino | q64 | 0.6725 | 0.6791 | 0.6755 | 0.7552 (rbf_scale) | no |
| rand | rad-dino | q128 | 0.7023 | 0.7052 | 0.7056 | 0.7540 (lr_full) | no |
| pca | medsiglip-448-v2 | small(4,8,12) | 0.7116 | 0.7144 | 0.7142 | 0.7601 (lr_full) | no |
| pca | medsiglip-448-v2 | q64 | 0.7514 | 0.7504 | 0.7501 | 0.7601 (lr_full) | no |
| pca | medsiglip-448-v2 | q128 | 0.7465 | 0.7459 | 0.7452 | 0.7601 (lr_full) | no |
| pca | rad-dino | small(4,8,12) | 0.7061 | 0.7087 | 0.7080 | 0.7540 (lr_full) | no |
| pca | rad-dino | q64 | 0.7548 | 0.7551 | 0.7532 | 0.7552 (rbf_scale) | no |
| pca | rad-dino | q128 | 0.7499 | 0.7491 | 0.7499 | 0.7540 (lr_full) | no |
| pls | medsiglip-448-v2 | small(4,8,12) | 0.7469 | 0.7503 | 0.7483 | 0.7601 (lr_full) | no |
| pls | medsiglip-448-v2 | q64 | 0.7197 | 0.7026 | 0.7188 | 0.7601 (lr_full) | no |
| pls | medsiglip-448-v2 | q128 | 0.7178 | 0.7001 | 0.7130 | 0.7601 (lr_full) | no |
| pls | rad-dino | small(4,8,12) | 0.7461 | 0.7146 | 0.7374 | 0.7540 (lr_full) | no |
| pls | rad-dino | q64 | 0.7308 | 0.6923 | 0.7122 | 0.7552 (rbf_scale) | no |
| pls | rad-dino | q128 | 0.7400 | 0.6930 | 0.7186 | 0.7540 (lr_full) | no |

Inner-CV AUC minus test AUC (leak check, arms A and B):

| arm | encoder | cell | method | runs | cv minus test | test AUC |
|---|---|---|---|---|---|---|
| rand | medsiglip-448-v2 | small(4,8,12) | rbf_cv | 60 | +0.0007 | 0.6553 |
| rand | medsiglip-448-v2 | small(4,8,12) | pqk_cv | 60 | +0.0024 | 0.6536 |
| rand | medsiglip-448-v2 | q64 | rbf_cv | 20 | -0.0020 | 0.7448 |
| rand | medsiglip-448-v2 | q64 | pqk_cv | 20 | -0.0017 | 0.7446 |
| rand | medsiglip-448-v2 | q128 | rbf_cv | 20 | -0.0005 | 0.7512 |
| rand | medsiglip-448-v2 | q128 | pqk_cv | 20 | +0.0005 | 0.7504 |
| rand | rad-dino | small(4,8,12) | rbf_cv | 60 | +0.0044 | 0.5665 |
| rand | rad-dino | small(4,8,12) | pqk_cv | 60 | +0.0070 | 0.5637 |
| rand | rad-dino | q64 | rbf_cv | 20 | -0.0070 | 0.6791 |
| rand | rad-dino | q64 | pqk_cv | 20 | -0.0013 | 0.6725 |
| rand | rad-dino | q128 | rbf_cv | 20 | +0.0018 | 0.7052 |
| rand | rad-dino | q128 | pqk_cv | 20 | +0.0040 | 0.7023 |
| pca | medsiglip-448-v2 | small(4,8,12) | rbf_cv | 60 | +0.0016 | 0.7144 |
| pca | medsiglip-448-v2 | small(4,8,12) | pqk_cv | 60 | +0.0026 | 0.7116 |
| pca | medsiglip-448-v2 | q64 | rbf_cv | 20 | +0.0025 | 0.7504 |
| pca | medsiglip-448-v2 | q64 | pqk_cv | 20 | +0.0017 | 0.7514 |
| pca | medsiglip-448-v2 | q128 | rbf_cv | 20 | +0.0002 | 0.7459 |
| pca | medsiglip-448-v2 | q128 | pqk_cv | 20 | -0.0008 | 0.7465 |
| pca | rad-dino | small(4,8,12) | rbf_cv | 60 | +0.0020 | 0.7087 |
| pca | rad-dino | small(4,8,12) | pqk_cv | 60 | +0.0027 | 0.7061 |
| pca | rad-dino | q64 | rbf_cv | 20 | -0.0061 | 0.7551 |
| pca | rad-dino | q64 | pqk_cv | 20 | -0.0060 | 0.7548 |
| pca | rad-dino | q128 | rbf_cv | 20 | -0.0021 | 0.7491 |
| pca | rad-dino | q128 | pqk_cv | 20 | -0.0022 | 0.7499 |
