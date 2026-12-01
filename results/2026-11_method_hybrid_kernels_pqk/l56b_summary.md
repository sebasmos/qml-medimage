# L56b summary: the PLS arm rerun fairly (reading of RUNBOOK row L56b)

Arm fair: 200 of 200 runs; complete and finite: True; |mean(inner-CV AUC minus test AUC)| at most 0.05 in every cell for rbf_cv and pqk_cv: True.
Arm null: 200 of 200 runs; complete and finite: True; |mean(inner-CV AUC minus test AUC)| at most 0.05 in every cell for rbf_cv and pqk_cv: True.

**Reading: the gap is real.** A = 5 of 6 cells of the fair arm with the 90 percent clustered interval of pqk_cv minus rbf_cv entirely above 0; N = 1 of 6 cells of the null arm with an interval excluding 0.

| arm | encoder | cell | contrast | seeds | mean | 90% clustered interval | class |
|---|---|---|---|---|---|---|---|
| fair | medsiglip-448-v2 | q128 | HB_alignf minus C7t_alignf | 20 | +0.0069 | [+0.0052, +0.0086] | above 0 |
| fair | medsiglip-448-v2 | q128 | fid_cv minus rbf_cv | 20 | +0.0129 | [+0.0063, +0.0195] | above 0 |
| fair | medsiglip-448-v2 | q128 | pqk_cv minus rbf_cv | 20 | +0.0178 | [+0.0104, +0.0248] | above 0 |
| fair | medsiglip-448-v2 | q64 | HB_alignf minus C7t_alignf | 20 | +0.0076 | [+0.0055, +0.0096] | above 0 |
| fair | medsiglip-448-v2 | q64 | fid_cv minus rbf_cv | 20 | +0.0162 | [+0.0111, +0.0213] | above 0 |
| fair | medsiglip-448-v2 | q64 | pqk_cv minus rbf_cv | 20 | +0.0170 | [+0.0096, +0.0242] | above 0 |
| fair | medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0132 | [+0.0103, +0.0163] | above 0 |
| fair | medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0020 | [-0.0035, -0.0004] | below 0 |
| fair | medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0034 | [-0.0055, -0.0013] | below 0 |
| fair | rad-dino | q128 | HB_alignf minus C7t_alignf | 20 | +0.0260 | [+0.0227, +0.0294] | above 0 |
| fair | rad-dino | q128 | fid_cv minus rbf_cv | 20 | +0.0256 | [+0.0201, +0.0312] | above 0 |
| fair | rad-dino | q128 | pqk_cv minus rbf_cv | 20 | +0.0470 | [+0.0388, +0.0553] | above 0 |
| fair | rad-dino | q64 | HB_alignf minus C7t_alignf | 20 | +0.0184 | [+0.0156, +0.0212] | above 0 |
| fair | rad-dino | q64 | fid_cv minus rbf_cv | 20 | +0.0199 | [+0.0159, +0.0241] | above 0 |
| fair | rad-dino | q64 | pqk_cv minus rbf_cv | 20 | +0.0385 | [+0.0313, +0.0457] | above 0 |
| fair | rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0246 | [+0.0219, +0.0273] | above 0 |
| fair | rad-dino | small(4,8,12) | fid_cv minus rbf_cv | 20 | +0.0228 | [+0.0196, +0.0260] | above 0 |
| fair | rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | 20 | +0.0315 | [+0.0249, +0.0384] | above 0 |
| null | medsiglip-448-v2 | q128 | HB_alignf minus C7t_alignf | 20 | +0.0000 | [-0.0014, +0.0015] | contains 0 |
| null | medsiglip-448-v2 | q128 | fid_cv minus rbf_cv | 20 | -0.0004 | [-0.0027, +0.0018] | contains 0 |
| null | medsiglip-448-v2 | q128 | pqk_cv minus rbf_cv | 20 | -0.0018 | [-0.0043, +0.0008] | contains 0 |
| null | medsiglip-448-v2 | q64 | HB_alignf minus C7t_alignf | 20 | +0.0002 | [-0.0015, +0.0019] | contains 0 |
| null | medsiglip-448-v2 | q64 | fid_cv minus rbf_cv | 20 | -0.0021 | [-0.0043, -0.0001] | below 0 |
| null | medsiglip-448-v2 | q64 | pqk_cv minus rbf_cv | 20 | -0.0019 | [-0.0042, +0.0003] | contains 0 |
| null | medsiglip-448-v2 | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0013 | [-0.0007, +0.0034] | contains 0 |
| null | medsiglip-448-v2 | small(4,8,12) | fid_cv minus rbf_cv | 20 | -0.0008 | [-0.0018, +0.0001] | contains 0 |
| null | medsiglip-448-v2 | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0010 | [-0.0027, +0.0007] | contains 0 |
| null | rad-dino | q128 | HB_alignf minus C7t_alignf | 20 | +0.0007 | [-0.0005, +0.0020] | contains 0 |
| null | rad-dino | q128 | fid_cv minus rbf_cv | 20 | -0.0018 | [-0.0034, -0.0001] | below 0 |
| null | rad-dino | q128 | pqk_cv minus rbf_cv | 20 | -0.0019 | [-0.0041, +0.0002] | contains 0 |
| null | rad-dino | q64 | HB_alignf minus C7t_alignf | 20 | -0.0001 | [-0.0014, +0.0013] | contains 0 |
| null | rad-dino | q64 | fid_cv minus rbf_cv | 20 | -0.0011 | [-0.0035, +0.0012] | contains 0 |
| null | rad-dino | q64 | pqk_cv minus rbf_cv | 20 | +0.0006 | [-0.0016, +0.0025] | contains 0 |
| null | rad-dino | small(4,8,12) | HB_alignf minus C7t_alignf | 20 | +0.0012 | [-0.0023, +0.0045] | contains 0 |
| null | rad-dino | small(4,8,12) | fid_cv minus rbf_cv | 20 | +0.0008 | [-0.0006, +0.0023] | contains 0 |
| null | rad-dino | small(4,8,12) | pqk_cv minus rbf_cv | 20 | -0.0028 | [-0.0051, -0.0006] | below 0 |

Mean test AUC (primary: tuned C for the singles, C = 1 for the sets), per arm and cell:

| arm | encoder | cell | pqk_cv | rbf_cv | fid_cv | HB_alignf | C7t_alignf |
|---|---|---|---|---|---|---|---|
| fair | medsiglip-448-v2 | small(4,8,12) | 0.7469 | 0.7503 | 0.7483 | 0.7460 | 0.7328 |
| fair | medsiglip-448-v2 | q64 | 0.7197 | 0.7026 | 0.7188 | 0.6643 | 0.6567 |
| fair | medsiglip-448-v2 | q128 | 0.7178 | 0.7001 | 0.7130 | 0.6552 | 0.6483 |
| fair | rad-dino | small(4,8,12) | 0.7461 | 0.7146 | 0.7374 | 0.7130 | 0.6884 |
| fair | rad-dino | q64 | 0.7308 | 0.6923 | 0.7122 | 0.6825 | 0.6641 |
| fair | rad-dino | q128 | 0.7400 | 0.6930 | 0.7186 | 0.6953 | 0.6693 |
| null | medsiglip-448-v2 | small(4,8,12) | 0.7046 | 0.7056 | 0.7048 | 0.6953 | 0.6941 |
| null | medsiglip-448-v2 | q64 | 0.7477 | 0.7496 | 0.7475 | 0.7481 | 0.7479 |
| null | medsiglip-448-v2 | q128 | 0.7435 | 0.7453 | 0.7449 | 0.7425 | 0.7425 |
| null | rad-dino | small(4,8,12) | 0.6701 | 0.6729 | 0.6737 | 0.6634 | 0.6622 |
| null | rad-dino | q64 | 0.7210 | 0.7204 | 0.7193 | 0.7202 | 0.7202 |
| null | rad-dino | q128 | 0.7243 | 0.7262 | 0.7245 | 0.7250 | 0.7243 |

Inner-CV AUC minus test AUC (leak check):

| arm | encoder | cell | method | runs | cv minus test | test AUC |
|---|---|---|---|---|---|---|
| fair | medsiglip-448-v2 | small(4,8,12) | rbf_cv | 60 | -0.0034 | 0.7503 |
| fair | medsiglip-448-v2 | small(4,8,12) | pqk_cv | 60 | -0.0043 | 0.7469 |
| fair | medsiglip-448-v2 | q64 | rbf_cv | 20 | -0.0054 | 0.7026 |
| fair | medsiglip-448-v2 | q64 | pqk_cv | 20 | -0.0016 | 0.7197 |
| fair | medsiglip-448-v2 | q128 | rbf_cv | 20 | -0.0162 | 0.7001 |
| fair | medsiglip-448-v2 | q128 | pqk_cv | 20 | -0.0055 | 0.7178 |
| fair | rad-dino | small(4,8,12) | rbf_cv | 60 | -0.0111 | 0.7146 |
| fair | rad-dino | small(4,8,12) | pqk_cv | 60 | -0.0076 | 0.7461 |
| fair | rad-dino | q64 | rbf_cv | 20 | -0.0187 | 0.6923 |
| fair | rad-dino | q64 | pqk_cv | 20 | -0.0038 | 0.7308 |
| fair | rad-dino | q128 | rbf_cv | 20 | -0.0172 | 0.6930 |
| fair | rad-dino | q128 | pqk_cv | 20 | -0.0050 | 0.7400 |
| null | medsiglip-448-v2 | small(4,8,12) | rbf_cv | 60 | -0.0067 | 0.7056 |
| null | medsiglip-448-v2 | small(4,8,12) | pqk_cv | 60 | -0.0062 | 0.7046 |
| null | medsiglip-448-v2 | q64 | rbf_cv | 20 | +0.0004 | 0.7496 |
| null | medsiglip-448-v2 | q64 | pqk_cv | 20 | +0.0014 | 0.7477 |
| null | medsiglip-448-v2 | q128 | rbf_cv | 20 | -0.0051 | 0.7453 |
| null | medsiglip-448-v2 | q128 | pqk_cv | 20 | -0.0036 | 0.7435 |
| null | rad-dino | small(4,8,12) | rbf_cv | 60 | -0.0071 | 0.6729 |
| null | rad-dino | small(4,8,12) | pqk_cv | 60 | -0.0044 | 0.6701 |
| null | rad-dino | q64 | rbf_cv | 20 | +0.0048 | 0.7204 |
| null | rad-dino | q64 | pqk_cv | 20 | +0.0042 | 0.7210 |
| null | rad-dino | q128 | rbf_cv | 20 | -0.0032 | 0.7262 |
| null | rad-dino | q128 | pqk_cv | 20 | -0.0008 | 0.7243 |
