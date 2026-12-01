# T07d stage B: the T07c training continued to at most 800 SPSA iterations with a stop rule, tuned on the wider grid

Runs: 80 of 80 (2 encoders x q 4, 8, 12, 64 x seeds 0 to 9; each run trains the fidelity and the projected circuit). Class rule and Holm family as T07c (8 cells per contrast); the Holm p over the 16 cells of both kernel types is given beside it. The untrained control is the wider-grid control of stage A (it does not depend on the training). Aggregates only.

**Stage B reading (rule of RUNBOOK.md): the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: fidelity q4, fidelity q8, fidelity q12, fidelity q64, projected q4, projected q8, projected q12, projected q64.**

Trained (stage B) minus untrained, 16 cells: 0 ahead, 14 tied, 2 behind. Trained minus the CV-tuned RBF, 16 cells: 0 ahead, 15 tied, 1 behind.

Converged by the rule (stop rule fired in at least 15 of 20 runs): fidelity q12, fidelity q4, fidelity q64, fidelity q8, projected q12, projected q4, projected q64, projected q8. Not converged: no cell.

Training lowers the test AUC (trained behind untrained) in: fidelity rad-dino q64; fidelity rad-dino q8.

Trained kernel behind the tuned RBF in: fidelity rad-dino q64.

| contrast | encoder | cell | n | mean | 95% interval | Holm p (8 cells) | class | Holm p (16 cells) | class (16) |
|---|---|---|---|---|---|---|---|---|---|
| fidT800w minus fidUw | medsiglip-448-v2 | q4 | 10 | -0.0025 | [-0.0154, +0.0103] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus fidUw | medsiglip-448-v2 | q8 | 10 | +0.0007 | [-0.0026, +0.0039] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus fidUw | medsiglip-448-v2 | q12 | 10 | -0.0040 | [-0.0118, +0.0039] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus fidUw | medsiglip-448-v2 | q64 | 10 | -0.0213 | [-0.0381, -0.0045] | 0.1123 | tied | 0.2620 | tied |
| fidT800w minus fidUw | rad-dino | q4 | 10 | -0.0030 | [-0.0093, +0.0032] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus fidUw | rad-dino | q8 | 10 | -0.0086 | [-0.0139, -0.0032] | 0.0399 | behind | 0.0854 | tied |
| fidT800w minus fidUw | rad-dino | q12 | 10 | -0.0075 | [-0.0154, +0.0003] | 0.2871 | tied | 0.6820 | tied |
| fidT800w minus fidUw | rad-dino | q64 | 10 | -0.0255 | [-0.0403, -0.0106] | 0.0301 | behind | 0.0602 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0028 | [-0.0158, +0.0102] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0028 | [-0.0008, +0.0064] | 0.4631 | tied | 0.9262 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0022 | [-0.0099, +0.0054] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0238 | [-0.0406, -0.0070] | 0.0760 | tied | 0.1629 | tied |
| fidT800w minus rbf_cv | rad-dino | q4 | 10 | -0.0010 | [-0.0081, +0.0061] | 1.0000 | tied | 1.0000 | tied |
| fidT800w minus rbf_cv | rad-dino | q8 | 10 | -0.0069 | [-0.0129, -0.0008] | 0.1787 | tied | 0.3873 | tied |
| fidT800w minus rbf_cv | rad-dino | q12 | 10 | -0.0082 | [-0.0174, +0.0010] | 0.3767 | tied | 0.7535 | tied |
| fidT800w minus rbf_cv | rad-dino | q64 | 10 | -0.0266 | [-0.0417, -0.0115] | 0.0256 | behind | 0.0512 | tied |
| fidT800w minus fidT200w | medsiglip-448-v2 | q4 | 10 | -0.0007 | [-0.0022, +0.0008] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | medsiglip-448-v2 | q8 | 10 | +0.0005 | [-0.0018, +0.0027] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | medsiglip-448-v2 | q12 | 10 | +0.0006 | [-0.0021, +0.0033] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | medsiglip-448-v2 | q64 | 10 | +0.0032 | [-0.0082, +0.0145] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q4 | 10 | -0.0001 | [-0.0002, +0.0001] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q8 | 10 | +0.0012 | [-0.0024, +0.0047] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q12 | 10 | -0.0030 | [-0.0093, +0.0033] | 1.0000 | tied |  |  |
| fidT800w minus fidT200w | rad-dino | q64 | 10 | -0.0015 | [-0.0138, +0.0109] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q4 | 10 | -0.0049 | [-0.0189, +0.0091] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q8 | 10 | +0.0027 | [-0.0010, +0.0065] | 0.5409 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q12 | 10 | -0.0016 | [-0.0098, +0.0066] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | medsiglip-448-v2 | q64 | 10 | -0.0247 | [-0.0421, -0.0074] | 0.0733 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q4 | 10 | -0.0030 | [-0.0110, +0.0049] | 1.0000 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q8 | 10 | -0.0054 | [-0.0116, +0.0007] | 0.4596 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q12 | 10 | -0.0081 | [-0.0181, +0.0019] | 0.5015 | tied |  |  |
| fidT800w minus fid_cv | rad-dino | q64 | 10 | -0.0240 | [-0.0402, -0.0078] | 0.0688 | tied |  |  |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q4 | 10 | +0.0027 | [-0.0038, +0.0093] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q8 | 10 | -0.0071 | [-0.0138, -0.0003] | 0.3410 | tied | 0.5542 | tied |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q12 | 10 | +0.0002 | [-0.0106, +0.0109] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q64 | 10 | -0.0109 | [-0.0245, +0.0027] | 0.6145 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q4 | 10 | -0.0008 | [-0.0091, +0.0075] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q8 | 10 | -0.0045 | [-0.0138, +0.0049] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q12 | 10 | -0.0037 | [-0.0104, +0.0030] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus pqkUw | rad-dino | q64 | 10 | -0.0134 | [-0.0272, +0.0005] | 0.3978 | tied | 0.6820 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | +0.0013 | [-0.0063, +0.0089] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0073 | [-0.0137, -0.0009] | 0.2141 | tied | 0.3873 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | +0.0001 | [-0.0112, +0.0114] | 1.0000 | tied | 1.0000 | tied |
| pqkT800w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0120 | [-0.0257, +0.0017] | 0.3914 | tied | 0.7535 | tied |
| pqkT800w minus rbf_cv | rad-dino | q4 | 10 | -0.0031 | [-0.0093, +0.0032] | 0.8755 | tied | 1.0000 | tied |
| pqkT800w minus rbf_cv | rad-dino | q8 | 10 | -0.0060 | [-0.0141, +0.0020] | 0.4932 | tied | 0.9262 | tied |
| pqkT800w minus rbf_cv | rad-dino | q12 | 10 | -0.0070 | [-0.0132, -0.0007] | 0.2141 | tied | 0.3873 | tied |
| pqkT800w minus rbf_cv | rad-dino | q64 | 10 | -0.0149 | [-0.0277, -0.0022] | 0.2141 | tied | 0.3746 | tied |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q4 | 10 | -0.0001 | [-0.0002, +0.0001] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q8 | 10 | -0.0003 | [-0.0010, +0.0004] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q12 | 10 | -0.0000 | [-0.0035, +0.0035] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | medsiglip-448-v2 | q64 | 10 | +0.0010 | [-0.0031, +0.0051] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q4 | 10 | -0.0013 | [-0.0037, +0.0011] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q8 | 10 | -0.0015 | [-0.0031, +0.0001] | 0.4523 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q12 | 10 | +0.0011 | [-0.0024, +0.0047] | 1.0000 | tied |  |  |
| pqkT800w minus pqkT200w | rad-dino | q64 | 10 | -0.0023 | [-0.0085, +0.0038] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q4 | 10 | +0.0064 | [-0.0068, +0.0196] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q8 | 10 | -0.0066 | [-0.0140, +0.0008] | 0.5106 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q12 | 10 | +0.0026 | [-0.0100, +0.0152] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | medsiglip-448-v2 | q64 | 10 | -0.0121 | [-0.0248, +0.0006] | 0.4736 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q4 | 10 | -0.0008 | [-0.0106, +0.0090] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q8 | 10 | -0.0020 | [-0.0137, +0.0096] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q12 | 10 | -0.0002 | [-0.0079, +0.0075] | 1.0000 | tied |  |  |
| pqkT800w minus pqk_cv | rad-dino | q64 | 10 | -0.0128 | [-0.0284, +0.0028] | 0.5779 | tied |  |  |

| contrast | encoder | cell | seeds | test subjects | mean | patient-clustered 90% | patient-clustered 95% | 90% excludes 0 |
|---|---|---|---|---|---|---|---|---|
| fidT800w minus fidUw | medsiglip-448-v2 | q4 | 10 | 2308 | -0.0025 | [-0.0089, +0.0041] | [-0.0099, +0.0054] | no |
| fidT800w minus fidUw | rad-dino | q4 | 10 | 2320 | -0.0030 | [-0.0069, +0.0009] | [-0.0077, +0.0017] | no |
| fidT800w minus fidUw | medsiglip-448-v2 | q8 | 10 | 2308 | +0.0007 | [-0.0033, +0.0049] | [-0.0042, +0.0058] | no |
| fidT800w minus fidUw | rad-dino | q8 | 10 | 2320 | -0.0086 | [-0.0139, -0.0033] | [-0.0148, -0.0024] | below |
| fidT800w minus fidUw | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0040 | [-0.0092, +0.0011] | [-0.0102, +0.0021] | no |
| fidT800w minus fidUw | rad-dino | q12 | 10 | 2320 | -0.0075 | [-0.0129, -0.0018] | [-0.0140, -0.0008] | below |
| fidT800w minus fidUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0213 | [-0.0318, -0.0112] | [-0.0336, -0.0089] | below |
| fidT800w minus fidUw | rad-dino | q64 | 10 | 2320 | -0.0255 | [-0.0351, -0.0151] | [-0.0375, -0.0132] | below |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q4 | 10 | 2308 | +0.0027 | [-0.0033, +0.0091] | [-0.0047, +0.0101] | no |
| pqkT800w minus pqkUw | rad-dino | q4 | 10 | 2320 | -0.0008 | [-0.0052, +0.0037] | [-0.0059, +0.0045] | no |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0071 | [-0.0137, -0.0006] | [-0.0149, +0.0006] | below |
| pqkT800w minus pqkUw | rad-dino | q8 | 10 | 2320 | -0.0045 | [-0.0099, +0.0011] | [-0.0110, +0.0023] | no |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q12 | 10 | 2308 | +0.0002 | [-0.0056, +0.0057] | [-0.0066, +0.0068] | no |
| pqkT800w minus pqkUw | rad-dino | q12 | 10 | 2320 | -0.0037 | [-0.0091, +0.0016] | [-0.0099, +0.0028] | no |
| pqkT800w minus pqkUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0109 | [-0.0185, -0.0030] | [-0.0202, -0.0015] | below |
| pqkT800w minus pqkUw | rad-dino | q64 | 10 | 2320 | -0.0134 | [-0.0214, -0.0054] | [-0.0229, -0.0040] | below |

| kernel | q | runs | stop rule fired | converged | iterations (median, min, max) | median kept iterate | median norm | median alignment gain, training subsample (at 200) | median alignment gain, held-out rows (at 200) | transfer ratio | transfer | runs with held-out gain above 0 | clipped share | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fidelity | 4 | 20 | 20 | yes | 200, 200, 370 | 200 | 3.028 | +0.0423 (+0.0423) | +0.0209 (+0.0202) | 0.49 | partly | 19 | 0.14 | yes |
| fidelity | 8 | 20 | 20 | yes | 210, 200, 430 | 205 | 4.497 | +0.0417 (+0.0413) | +0.0168 (+0.0168) | 0.40 | partly | 15 | 0.26 | yes |
| fidelity | 12 | 20 | 20 | yes | 270, 200, 670 | 265 | 6.111 | +0.0418 (+0.0348) | +0.0048 (+0.0032) | 0.12 | partly | 16 | 0.27 | yes |
| fidelity | 64 | 20 | 18 | yes | 600, 490, 800 | 595 | 15.405 | +0.0619 (+0.0213) | +0.0195 (+0.0069) | 0.32 | partly | 18 | 0.99 | yes |
| projected | 4 | 20 | 20 | yes | 200, 200, 240 | 200 | 2.946 | +0.0307 (+0.0307) | +0.0114 (+0.0115) | 0.37 | partly | 20 | 0.15 | yes |
| projected | 8 | 20 | 20 | yes | 215, 200, 320 | 210 | 4.340 | +0.0362 (+0.0361) | +0.0091 (+0.0085) | 0.25 | partly | 17 | 0.15 | yes |
| projected | 12 | 20 | 20 | yes | 245, 200, 290 | 245 | 5.833 | +0.0436 (+0.0431) | +0.0097 (+0.0094) | 0.22 | partly | 14 | 0.23 | yes |
| projected | 64 | 20 | 20 | yes | 435, 330, 510 | 435 | 14.049 | +0.0538 (+0.0363) | +0.0069 (+0.0049) | 0.13 | partly | 17 | 0.44 | yes |

Tuning picks on the wider grid (share of runs at an edge of the grid; the RBF reference is the stored column of the same runs):

| method | q | runs | smallest scale picked | largest scale picked | smallest multiplier | largest multiplier | any edge | scale counts | multiplier counts |
|---|---|---|---|---|---|---|---|---|---|
| fidT800w | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:6 0.25:5 0.125:5 0.0625:1 |  |
| fidT800w | 8 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:5 0.25:7 0.125:4 0.0625:1 |  |
| fidT800w | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:4 0.25:5 0.125:8 |  |
| fidT800w | 64 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:1 0.25:10 0.125:6 |  |
| fidT200w | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:7 0.25:5 0.125:4 0.0625:1 |  |
| fidT200w | 8 | 20 | 0.00 | 0.20 |  |  | 0.20 | 1:4 0.5:4 0.25:7 0.125:4 0.0625:1 |  |
| fidT200w | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:4 0.25:3 0.125:10 |  |
| fidT200w | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 0.125:13 |  |
| fidUw | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:6 0.25:9 0.125:5 |  |
| fidUw | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:4 0.25:12 0.125:4 |  |
| fidUw | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:17 0.125:3 |  |
| fidUw | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:9 0.125:11 |  |
| pqkT800w | 4 | 20 | 0.30 | 0.25 | 0.40 | 0.00 | 0.70 | 1:5 0.5:1 0.25:3 0.125:2 0.0625:3 0.03125:6 | 0.0625:8 0.125:4 0.25:4 0.5:1 1:1 2:2 |
| pqkT800w | 8 | 20 | 0.25 | 0.15 | 0.20 | 0.00 | 0.55 | 1:3 0.5:2 0.25:6 0.125:2 0.0625:2 0.03125:5 | 0.0625:4 0.125:5 0.25:4 0.5:5 1:1 4:1 |
| pqkT800w | 12 | 20 | 0.40 | 0.10 | 0.05 | 0.00 | 0.55 | 1:2 0.5:2 0.25:3 0.125:4 0.0625:1 0.03125:8 | 0.0625:1 0.125:5 0.25:9 0.5:5 |
| pqkT800w | 64 | 20 | 0.30 | 0.05 | 0.00 | 0.00 | 0.35 | 1:1 0.5:3 0.25:5 0.125:2 0.0625:3 0.03125:6 | 0.25:2 0.5:11 1:7 |
| pqkT200w | 4 | 20 | 0.35 | 0.30 | 0.45 | 0.00 | 0.75 | 1:6 0.5:1 0.25:2 0.125:2 0.0625:2 0.03125:7 | 0.0625:9 0.125:3 0.25:4 0.5:1 1:1 2:2 |
| pqkT200w | 8 | 20 | 0.35 | 0.10 | 0.15 | 0.00 | 0.50 | 1:2 0.5:3 0.25:5 0.125:1 0.0625:2 0.03125:7 | 0.0625:3 0.125:5 0.25:4 0.5:5 1:2 4:1 |
| pqkT200w | 12 | 20 | 0.15 | 0.10 | 0.10 | 0.00 | 0.30 | 1:2 0.5:2 0.25:3 0.125:5 0.0625:5 0.03125:3 | 0.0625:2 0.125:6 0.25:9 0.5:3 |
| pqkT200w | 64 | 20 | 0.35 | 0.05 | 0.00 | 0.00 | 0.40 | 1:1 0.25:5 0.125:2 0.0625:5 0.03125:7 | 0.25:4 0.5:9 1:7 |
| pqkUw | 4 | 20 | 0.40 | 0.05 | 0.45 | 0.00 | 0.75 | 1:1 0.5:3 0.25:4 0.125:1 0.0625:3 0.03125:8 | 0.0625:9 0.125:3 0.25:2 0.5:3 1:2 2:1 |
| pqkUw | 8 | 20 | 0.45 | 0.05 | 0.05 | 0.00 | 0.50 | 1:1 0.5:4 0.25:4 0.0625:2 0.03125:9 | 0.0625:1 0.125:10 0.25:3 0.5:6 |
| pqkUw | 12 | 20 | 0.30 | 0.05 | 0.05 | 0.00 | 0.40 | 1:1 0.5:2 0.25:2 0.125:5 0.0625:4 0.03125:6 | 0.0625:1 0.125:4 0.25:11 0.5:4 |
| pqkUw | 64 | 20 | 0.60 | 0.00 | 0.00 | 0.00 | 0.60 | 0.5:3 0.25:1 0.125:1 0.0625:3 0.03125:12 | 0.125:2 0.25:4 0.5:5 1:9 |
| rbf_cv (stored reference) | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:5 1/16:7 1/2:3 1/64:5 |  |
| rbf_cv (stored reference) | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:6 1:2 1/16:12 |  |
| rbf_cv (stored reference) | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:11 1/16:8 1/2:1 |  |
| rbf_cv (stored reference) | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 1:3 1/16:1 1/2:9 |  |
