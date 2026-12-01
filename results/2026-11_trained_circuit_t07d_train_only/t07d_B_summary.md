# T07d stage B: the T07c training continued to at most 800 SPSA iterations with a stop rule, tuned on the wider grid

Runs: 80 of 80 (2 encoders x q 4, 8, 12, 64 x seeds 0 to 9; each run trains the fidelity and the projected circuit). Class rule and Holm family as T07c (8 cells per contrast); the Holm p over the 16 cells of both kernel types is given beside it. The untrained control is the wider-grid control of stage A (it does not depend on the training). Aggregates only.

**No reading: the validity check of stage A fails or is missing.** Mechanical outcome, for information only: the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: fidelity q4, fidelity q8, fidelity q12, fidelity q64, projected q4, projected q8, projected q12, projected q64.

Trained (stage B) minus untrained, 16 cells: 0 ahead, 14 tied, 2 behind. Trained minus the CV-tuned RBF, 16 cells: 0 ahead, 15 tied, 1 behind.

Converged by the rule (stop rule fired in at least 15 of 20 runs): fidelity q12, fidelity q4, fidelity q64, fidelity q8, projected q12, projected q4, projected q64, projected q8. Not converged: no cell.

Training lowers the test AUC (trained behind untrained) in: fidelity medsiglip-448-v2 q64; fidelity rad-dino q12.

Trained kernel behind the tuned RBF in: fidelity medsiglip-448-v2 q64.

| contrast | encoder | cell | n | mean | 95% interval | Holm p (8 cells) | class | Holm p (16 cells) | class (16) |
|---|---|---|---|---|---|---|---|---|---|
| fidT800w minus fidUw | medsiglip-448-v2 | q4 | 10 | -0.0027 | [-0.0155, +0.0102] | 0.6513 | tied | 1.0000 | tied |
| fidT800w minus fidUw | medsiglip-448-v2 | q8 | 10 | -0.0036 | [-0.0069, -0.0003] | 0.1710 | tied | 0.4446 | tied |
| fidT800w minus fidUw | medsiglip-448-v2 | q12 | 10 | -0.0065 | [-0.0151, +0.0020] | 0.3565 | tied | 1.0000 | tied |
| fidT800w minus fidUw | medsiglip-448-v2 | q64 | 10 | -0.0249 | [-0.0408, -0.0091] | 0.0481 | behind | 0.0962 | tied |
| fidT800w minus fidUw | rad-dino | q4 | 10 | -0.0031 | [-0.0093, +0.0031] | 0.5766 | tied | 1.0000 | tied |
| fidT800w minus fidUw | rad-dino | q8 | 10 | -0.0078 | [-0.0153, -0.0004] | 0.1710 | tied | 0.4936 | tied |
| fidT800w minus fidUw | rad-dino | q12 | 10 | -0.0063 | [-0.0103, -0.0023] | 0.0481 | behind | 0.0962 | tied |
| fidT800w minus fidUw | rad-dino | q64 | 10 | -0.0331 | [-0.0614, -0.0049] | 0.1583 | tied | 0.3693 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0029 | [-0.0160, +0.0103] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0017 | [-0.0060, +0.0025] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0049 | [-0.0142, +0.0043] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0260 | [-0.0424, -0.0097] | 0.0452 | behind | 0.0905 | tied |
| fidT800w minus rbf_cv | rad-dino | q4 | 10 | -0.0011 | [-0.0081, +0.0060] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | rad-dino | q8 | 10 | -0.0062 | [-0.0151, +0.0027] | 0.7514 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | rad-dino | q12 | 10 | -0.0068 | [-0.0118, -0.0019] | 0.0843 | tied | 0.1806 | tied |
| fidT800w minus rbf_cv | rad-dino | q64 | 10 | -0.0342 | [-0.0620, -0.0064] | 0.1282 | tied | 0.2992 | tied |
| fidT800w minus fidT200w | medsiglip-448-v2 | q4 | 10 | -0.0007 | [-0.0022, +0.0008] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | medsiglip-448-v2 | q8 | 10 | +0.0004 | [-0.0001, +0.0008] | 0.6352 | tied |  |  |
| fidT800w minus fidT200w | medsiglip-448-v2 | q12 | 10 | -0.0020 | [-0.0053, +0.0013] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | medsiglip-448-v2 | q64 | 10 | -0.0005 | [-0.0138, +0.0128] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q4 | 10 | -0.0001 | [-0.0002, +0.0001] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q8 | 10 | -0.0014 | [-0.0043, +0.0014] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q12 | 10 | -0.0024 | [-0.0053, +0.0005] | 0.6940 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q64 | 10 | +0.0021 | [-0.0120, +0.0163] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q4 | 10 | -0.0052 | [-0.0192, +0.0089] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q8 | 10 | -0.0017 | [-0.0060, +0.0025] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q12 | 10 | -0.0043 | [-0.0142, +0.0056] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q64 | 10 | -0.0245 | [-0.0408, -0.0082] | 0.0626 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q4 | 10 | -0.0030 | [-0.0109, +0.0048] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q8 | 10 | -0.0048 | [-0.0129, +0.0033] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q12 | 10 | -0.0069 | [-0.0123, -0.0016] | 0.1183 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q64 | 10 | -0.0315 | [-0.0601, -0.0030] | 0.2041 | tied |  |  |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q4 | 10 | +0.0026 | [-0.0047, +0.0099] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q8 | 10 | -0.0045 | [-0.0102, +0.0013] | 0.6723 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q12 | 10 | -0.0009 | [-0.0107, +0.0089] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q64 | 10 | -0.0142 | [-0.0303, +0.0019] | 0.5441 | tied | 0.7772 | tied |
| pqkT800w minus pqkUw | rad-dino | q4 | 10 | -0.0036 | [-0.0169, +0.0097] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q8 | 10 | -0.0060 | [-0.0145, +0.0026] | 0.6723 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q12 | 10 | -0.0058 | [-0.0135, +0.0019] | 0.6723 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q64 | 10 | -0.0141 | [-0.0278, -0.0005] | 0.3489 | tied | 0.4936 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | +0.0012 | [-0.0067, +0.0091] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0051 | [-0.0111, +0.0010] | 0.3625 | tied | 0.8157 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0010 | [-0.0116, +0.0095] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0154 | [-0.0313, +0.0005] | 0.3376 | tied | 0.6190 | tied |
| pqkT800w minus rbf_cv | rad-dino | q4 | 10 | -0.0059 | [-0.0175, +0.0058] | 0.8568 | tied | 1.0000 | tied |
| pqkT800w minus rbf_cv | rad-dino | q8 | 10 | -0.0074 | [-0.0156, +0.0007] | 0.3499 | tied | 0.6998 | tied |
| pqkT800w minus rbf_cv | rad-dino | q12 | 10 | -0.0095 | [-0.0180, -0.0011] | 0.2199 | tied | 0.3770 | tied |
| pqkT800w minus rbf_cv | rad-dino | q64 | 10 | -0.0157 | [-0.0288, -0.0026] | 0.1904 | tied | 0.3095 | tied |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q4 | 10 | -0.0000 | [-0.0001, +0.0001] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q8 | 10 | -0.0000 | [-0.0005, +0.0004] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q12 | 10 | +0.0022 | [-0.0022, +0.0065] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q64 | 10 | +0.0004 | [-0.0102, +0.0110] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q4 | 10 | -0.0008 | [-0.0029, +0.0014] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q8 | 10 | +0.0002 | [-0.0024, +0.0028] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q12 | 10 | -0.0010 | [-0.0041, +0.0022] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q64 | 10 | +0.0017 | [-0.0054, +0.0088] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q4 | 10 | +0.0071 | [-0.0050, +0.0192] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q8 | 10 | -0.0042 | [-0.0104, +0.0020] | 0.9416 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q12 | 10 | +0.0010 | [-0.0110, +0.0130] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q64 | 10 | -0.0148 | [-0.0302, +0.0006] | 0.4597 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q4 | 10 | -0.0035 | [-0.0191, +0.0121] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q8 | 10 | -0.0033 | [-0.0120, +0.0054] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q12 | 10 | -0.0036 | [-0.0137, +0.0065] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q64 | 10 | -0.0136 | [-0.0278, +0.0007] | 0.4597 | tied |  |  |

| contrast | encoder | cell | seeds | test subjects | mean | patient-clustered 90% | patient-clustered 95% | 90% excludes 0 |
|---|---|---|---|---|---|---|---|---|
| fidT800w minus fidUw | medsiglip-448-v2 | q4 | 10 | 2308 | -0.0027 | [-0.0090, +0.0040] | [-0.0101, +0.0053] | no |
| fidT800w minus fidUw | rad-dino | q4 | 10 | 2320 | -0.0031 | [-0.0070, +0.0009] | [-0.0077, +0.0016] | no |
| fidT800w minus fidUw | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0036 | [-0.0079, +0.0011] | [-0.0087, +0.0020] | no |
| fidT800w minus fidUw | rad-dino | q8 | 10 | 2320 | -0.0078 | [-0.0132, -0.0019] | [-0.0144, -0.0010] | below |
| fidT800w minus fidUw | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0065 | [-0.0123, -0.0005] | [-0.0133, +0.0003] | below |
| fidT800w minus fidUw | rad-dino | q12 | 10 | 2320 | -0.0063 | [-0.0119, -0.0005] | [-0.0133, +0.0006] | below |
| fidT800w minus fidUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0249 | [-0.0359, -0.0146] | [-0.0377, -0.0125] | below |
| fidT800w minus fidUw | rad-dino | q64 | 10 | 2320 | -0.0331 | [-0.0431, -0.0229] | [-0.0455, -0.0210] | below |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q4 | 10 | 2308 | +0.0026 | [-0.0038, +0.0088] | [-0.0050, +0.0099] | no |
| pqkT800w minus pqkUw | rad-dino | q4 | 10 | 2320 | -0.0036 | [-0.0089, +0.0020] | [-0.0101, +0.0031] | no |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0045 | [-0.0094, +0.0003] | [-0.0103, +0.0012] | no |
| pqkT800w minus pqkUw | rad-dino | q8 | 10 | 2320 | -0.0060 | [-0.0120, +0.0001] | [-0.0131, +0.0012] | no |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0009 | [-0.0062, +0.0044] | [-0.0071, +0.0055] | no |
| pqkT800w minus pqkUw | rad-dino | q12 | 10 | 2320 | -0.0058 | [-0.0122, +0.0005] | [-0.0132, +0.0017] | no |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0142 | [-0.0228, -0.0057] | [-0.0246, -0.0040] | below |
| pqkT800w minus pqkUw | rad-dino | q64 | 10 | 2320 | -0.0141 | [-0.0225, -0.0056] | [-0.0241, -0.0039] | below |

| kernel | q | runs | stop rule fired | converged | iterations (median, min, max) | median kept iterate | median norm | median alignment gain, training subsample (at 200) | median alignment gain, held-out rows (at 200) | transfer ratio | transfer | runs with held-out gain above 0 | clipped share | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fidelity | 4 | 20 | 20 | yes | 200, 200, 370 | 200 | 2.949 | +0.0417 (+0.0417) | +0.0204 (+0.0201) | 0.49 | partly | 18 | 0.14 | yes |
| fidelity | 8 | 20 | 20 | yes | 200, 200, 510 | 200 | 4.683 | +0.0421 (+0.0403) | +0.0152 (+0.0122) | 0.36 | partly | 15 | 0.24 | yes |
| fidelity | 12 | 20 | 20 | yes | 260, 200, 550 | 260 | 5.905 | +0.0397 (+0.0367) | +0.0070 (+0.0043) | 0.18 | partly | 14 | 0.29 | yes |
| fidelity | 64 | 20 | 17 | yes | 570, 420, 800 | 570 | 15.808 | +0.0509 (+0.0187) | +0.0153 (+0.0053) | 0.30 | partly | 18 | 0.99 | yes |
| projected | 4 | 20 | 20 | yes | 200, 200, 240 | 200 | 2.930 | +0.0307 (+0.0307) | +0.0114 (+0.0115) | 0.37 | partly | 19 | 0.14 | yes |
| projected | 8 | 20 | 20 | yes | 210, 200, 460 | 205 | 4.161 | +0.0353 (+0.0342) | +0.0114 (+0.0111) | 0.32 | partly | 18 | 0.14 | yes |
| projected | 12 | 20 | 20 | yes | 255, 200, 330 | 255 | 6.021 | +0.0439 (+0.0431) | +0.0128 (+0.0104) | 0.29 | partly | 15 | 0.23 | yes |
| projected | 64 | 20 | 20 | yes | 415, 350, 530 | 415 | 14.845 | +0.0546 (+0.0390) | +0.0072 (+0.0030) | 0.13 | partly | 19 | 0.44 | yes |

Tuning picks on the wider grid (share of runs at an edge of the grid; the RBF reference is the stored column of the same runs):

| method | q | runs | smallest scale picked | largest scale picked | smallest multiplier | largest multiplier | any edge | scale counts | multiplier counts |
|---|---|---|---|---|---|---|---|---|---|
| fidT800w | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:6 0.25:5 0.125:5 0.0625:1 |  |
| fidT800w | 8 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:5 0.25:4 0.125:6 0.0625:2 |  |
| fidT800w | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:5 0.25:3 0.125:9 |  |
| fidT800w | 64 | 20 | 0.00 | 0.05 |  |  | 0.05 | 1:1 0.5:1 0.25:9 0.125:9 |  |
| fidT200w | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:7 0.25:5 0.125:4 0.0625:1 |  |
| fidT200w | 8 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:5 0.25:4 0.125:7 0.0625:1 |  |
| fidT200w | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:6 0.25:2 0.125:9 |  |
| fidT200w | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:1 0.25:4 0.125:15 |  |
| fidUw | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:6 0.25:9 0.125:5 |  |
| fidUw | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:4 0.25:12 0.125:4 |  |
| fidUw | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:17 0.125:3 |  |
| fidUw | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 0.125:13 |  |
| pqkT800w | 4 | 20 | 0.25 | 0.25 | 0.40 | 0.00 | 0.65 | 1:5 0.5:2 0.25:4 0.125:2 0.0625:2 0.03125:5 | 0.0625:8 0.125:4 0.25:2 0.5:2 1:1 2:2 4:1 |
| pqkT800w | 8 | 20 | 0.25 | 0.10 | 0.15 | 0.00 | 0.40 | 1:2 0.5:3 0.25:5 0.125:3 0.0625:2 0.03125:5 | 0.0625:3 0.125:2 0.25:7 0.5:4 1:4 |
| pqkT800w | 12 | 20 | 0.25 | 0.00 | 0.05 | 0.00 | 0.30 | 0.5:5 0.25:4 0.125:2 0.0625:4 0.03125:5 | 0.0625:1 0.125:8 0.25:8 0.5:2 1:1 |
| pqkT800w | 64 | 20 | 0.30 | 0.15 | 0.00 | 0.00 | 0.45 | 1:3 0.5:2 0.25:2 0.125:4 0.0625:3 0.03125:6 | 0.25:2 0.5:16 1:1 4:1 |
| pqkT200w | 4 | 20 | 0.20 | 0.30 | 0.40 | 0.00 | 0.65 | 1:6 0.5:2 0.25:3 0.125:2 0.0625:3 0.03125:4 | 0.0625:8 0.125:4 0.25:2 0.5:2 1:1 2:2 4:1 |
| pqkT200w | 8 | 20 | 0.40 | 0.10 | 0.15 | 0.00 | 0.55 | 1:2 0.5:2 0.25:3 0.125:4 0.0625:1 0.03125:8 | 0.0625:3 0.125:4 0.25:6 0.5:4 1:3 |
| pqkT200w | 12 | 20 | 0.10 | 0.05 | 0.05 | 0.00 | 0.20 | 1:1 0.5:5 0.25:2 0.125:6 0.0625:4 0.03125:2 | 0.0625:1 0.125:9 0.25:6 0.5:3 1:1 |
| pqkT200w | 64 | 20 | 0.20 | 0.15 | 0.05 | 0.00 | 0.35 | 1:3 0.5:1 0.25:6 0.125:3 0.0625:3 0.03125:4 | 0.0625:1 0.25:3 0.5:14 1:1 4:1 |
| pqkUw | 4 | 20 | 0.50 | 0.05 | 0.45 | 0.00 | 0.75 | 1:1 0.5:3 0.25:4 0.125:1 0.0625:1 0.03125:10 | 0.0625:9 0.125:3 0.25:2 0.5:3 1:2 2:1 |
| pqkUw | 8 | 20 | 0.35 | 0.05 | 0.10 | 0.00 | 0.50 | 1:1 0.5:4 0.25:4 0.0625:4 0.03125:7 | 0.0625:2 0.125:9 0.25:3 0.5:6 |
| pqkUw | 12 | 20 | 0.35 | 0.05 | 0.05 | 0.00 | 0.45 | 1:1 0.5:3 0.25:2 0.125:5 0.0625:2 0.03125:7 | 0.0625:1 0.125:4 0.25:9 0.5:6 |
| pqkUw | 64 | 20 | 0.65 | 0.00 | 0.00 | 0.00 | 0.65 | 0.5:3 0.25:1 0.125:2 0.0625:1 0.03125:13 | 0.125:2 0.25:4 0.5:5 1:9 |
| rbf_cv (stored TO reference) | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:5 1/16:7 1/2:3 1/64:5 |  |
| rbf_cv (stored TO reference) | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:6 1:2 1/16:12 |  |
| rbf_cv (stored TO reference) | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:11 1/16:8 1/2:1 |  |
| rbf_cv (stored TO reference) | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:8 1:3 1/16:1 1/2:8 |  |
