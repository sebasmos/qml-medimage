# T07d stage A: the stored T07c parameters (200 iterations) and the untrained control, both tuned on the wider grid (no training in this stage)

Runs: 80 of 80. Wider grid: angle scales 1 to 1/32 (T07c: 1 to 1/8); projected-kernel gamma multipliers 1/16 to 16 (T07c: 1/4 to 4). Same folds, same test rows, same class rule and Holm family as T07c (8 cells per contrast); the Holm p over the 16 cells of both kernel types is given beside it. Aggregates only.

**Stage A reading (rule of RUNBOOK.md): the q = 64 fidelity loss of T07c is NOT a grid artefact (trained minus untrained stays outside plus or minus 0.005 AUC for both encoders on the wider grid; class: medsiglip-448-v2 behind, rad-dino behind).**

Trained (200 iterations) minus untrained on the wider grid, 16 cells: fidelity 0 ahead, 5 tied, 3 behind; projected 0 ahead, 8 tied, 0 behind. Trained minus the CV-tuned RBF, 16 cells: 0 ahead, 14 tied, 2 behind.

Validity, untrained controls on the T07c grid against T07c: mean absolute AUC difference 3.9e-05, largest 0.0002 over 160 entries (valid).
Validity, trained (200 iterations) on the T07c grid against T07c: mean absolute AUC difference 4.7e-05, largest 0.0003 over 160 entries (valid).

| contrast | encoder | cell | n | mean | 95% interval | Holm p (8 cells) | class | Holm p (16 cells) | class (16) |
|---|---|---|---|---|---|---|---|---|---|
| fidT200w minus fidUw | medsiglip-448-v2 | q4 | 10 | -0.0019 | [-0.0148, +0.0111] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus fidUw | medsiglip-448-v2 | q8 | 10 | +0.0002 | [-0.0027, +0.0032] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus fidUw | medsiglip-448-v2 | q12 | 10 | -0.0046 | [-0.0129, +0.0037] | 0.9704 | tied | 1.0000 | tied |
| fidT200w minus fidUw | medsiglip-448-v2 | q64 | 10 | -0.0244 | [-0.0381, -0.0107] | 0.0218 | behind | 0.0445 | behind |
| fidT200w minus fidUw | rad-dino | q4 | 10 | -0.0030 | [-0.0092, +0.0033] | 0.9704 | tied | 1.0000 | tied |
| fidT200w minus fidUw | rad-dino | q8 | 10 | -0.0097 | [-0.0156, -0.0038] | 0.0277 | behind | 0.0646 | tied |
| fidT200w minus fidUw | rad-dino | q12 | 10 | -0.0045 | [-0.0091, +0.0001] | 0.2629 | tied | 0.6703 | tied |
| fidT200w minus fidUw | rad-dino | q64 | 10 | -0.0240 | [-0.0373, -0.0107] | 0.0218 | behind | 0.0435 | behind |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0021 | [-0.0152, +0.0110] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0023 | [-0.0016, +0.0063] | 0.8635 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0029 | [-0.0108, +0.0051] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0269 | [-0.0410, -0.0129] | 0.0133 | behind | 0.0285 | behind |
| fidT200w minus rbf_cv | rad-dino | q4 | 10 | -0.0009 | [-0.0080, +0.0062] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | rad-dino | q8 | 10 | -0.0080 | [-0.0147, -0.0014] | 0.1384 | tied | 0.2998 | tied |
| fidT200w minus rbf_cv | rad-dino | q12 | 10 | -0.0052 | [-0.0105, +0.0002] | 0.2893 | tied | 0.5785 | tied |
| fidT200w minus rbf_cv | rad-dino | q64 | 10 | -0.0252 | [-0.0370, -0.0133] | 0.0076 | behind | 0.0153 | behind |
| fidT200w minus fid_cv | medsiglip-448-v2 | q4 | 10 | -0.0042 | [-0.0184, +0.0099] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | medsiglip-448-v2 | q8 | 10 | +0.0023 | [-0.0018, +0.0064] | 0.9587 | tied |  |  |
| fidT200w minus fid_cv | medsiglip-448-v2 | q12 | 10 | -0.0022 | [-0.0109, +0.0065] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | medsiglip-448-v2 | q64 | 10 | -0.0279 | [-0.0433, -0.0125] | 0.0215 | behind |  |  |
| fidT200w minus fid_cv | rad-dino | q4 | 10 | -0.0030 | [-0.0110, +0.0050] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q8 | 10 | -0.0066 | [-0.0134, +0.0002] | 0.3341 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q12 | 10 | -0.0051 | [-0.0109, +0.0007] | 0.3937 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q64 | 10 | -0.0226 | [-0.0361, -0.0090] | 0.0317 | behind |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0002 | [-0.0012, +0.0007] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0021 | [-0.0016, +0.0058] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q12 | 10 | +0.0017 | [-0.0012, +0.0047] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0025 | [-0.0049, -0.0001] | 0.3459 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q4 | 10 | +0.0021 | [-0.0010, +0.0051] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q8 | 10 | +0.0017 | [-0.0014, +0.0048] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q12 | 10 | -0.0006 | [-0.0025, +0.0013] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q64 | 10 | -0.0011 | [-0.0043, +0.0020] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | medsiglip-448-v2 | q4 | 10 | -0.0004 | [-0.0014, +0.0005] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | medsiglip-448-v2 | q8 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | medsiglip-448-v2 | q12 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | medsiglip-448-v2 | q64 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | rad-dino | q4 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | rad-dino | q8 | 10 | -0.0006 | [-0.0020, +0.0008] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | rad-dino | q12 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | rad-dino | q64 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | medsiglip-448-v2 | q4 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | medsiglip-448-v2 | q8 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | medsiglip-448-v2 | q12 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | medsiglip-448-v2 | q64 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | rad-dino | q4 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | rad-dino | q8 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | rad-dino | q12 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidUw minus fidUn | rad-dino | q64 | 10 | +0.0000 | [+0.0000, +0.0000] | 1.0000 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q4 | 10 | -0.0014 | [-0.0143, +0.0114] | 1.0000 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q8 | 10 | +0.0002 | [-0.0027, +0.0032] | 1.0000 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q12 | 10 | -0.0046 | [-0.0129, +0.0037] | 0.9704 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q64 | 10 | -0.0244 | [-0.0381, -0.0107] | 0.0218 | behind |  |  |
| fidT200n minus fidUn | rad-dino | q4 | 10 | -0.0030 | [-0.0092, +0.0033] | 0.9704 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q8 | 10 | -0.0091 | [-0.0156, -0.0026] | 0.0676 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q12 | 10 | -0.0045 | [-0.0091, +0.0001] | 0.2629 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q64 | 10 | -0.0240 | [-0.0373, -0.0107] | 0.0218 | behind |  |  |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q4 | 10 | +0.0028 | [-0.0037, +0.0093] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q8 | 10 | -0.0068 | [-0.0136, +0.0001] | 0.4125 | tied | 0.6703 | tied |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q12 | 10 | +0.0002 | [-0.0104, +0.0107] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q64 | 10 | -0.0119 | [-0.0266, +0.0028] | 0.6009 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q4 | 10 | +0.0005 | [-0.0084, +0.0093] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q8 | 10 | -0.0029 | [-0.0121, +0.0062] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q12 | 10 | -0.0048 | [-0.0113, +0.0017] | 0.6350 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q64 | 10 | -0.0110 | [-0.0223, +0.0003] | 0.4125 | tied | 0.6703 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | +0.0013 | [-0.0062, +0.0089] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0070 | [-0.0137, -0.0004] | 0.2448 | tied | 0.4488 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | +0.0001 | [-0.0107, +0.0110] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0130 | [-0.0277, +0.0017] | 0.3824 | tied | 0.6883 | tied |
| pqkT200w minus rbf_cv | rad-dino | q4 | 10 | -0.0018 | [-0.0093, +0.0057] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | rad-dino | q8 | 10 | -0.0045 | [-0.0125, +0.0035] | 0.9322 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | rad-dino | q12 | 10 | -0.0081 | [-0.0142, -0.0021] | 0.1130 | tied | 0.1978 | tied |
| pqkT200w minus rbf_cv | rad-dino | q64 | 10 | -0.0126 | [-0.0231, -0.0021] | 0.1681 | tied | 0.2998 | tied |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q4 | 10 | +0.0065 | [-0.0067, +0.0197] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q8 | 10 | -0.0063 | [-0.0138, +0.0012] | 0.6172 | tied |  |  |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q12 | 10 | +0.0026 | [-0.0096, +0.0149] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q64 | 10 | -0.0131 | [-0.0271, +0.0010] | 0.5159 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q4 | 10 | +0.0005 | [-0.0100, +0.0111] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q8 | 10 | -0.0005 | [-0.0120, +0.0109] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q12 | 10 | -0.0014 | [-0.0095, +0.0068] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q64 | 10 | -0.0104 | [-0.0232, +0.0023] | 0.6172 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0015 | [-0.0055, +0.0025] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0003 | [-0.0025, +0.0020] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0001 | [-0.0027, +0.0026] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0011 | [-0.0026, +0.0004] | 0.7926 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q4 | 10 | -0.0023 | [-0.0086, +0.0041] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q8 | 10 | -0.0016 | [-0.0035, +0.0003] | 0.7181 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q12 | 10 | -0.0033 | [-0.0089, +0.0023] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q64 | 10 | -0.0016 | [-0.0035, +0.0004] | 0.7405 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q4 | 10 | -0.0010 | [-0.0081, +0.0061] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q8 | 10 | -0.0007 | [-0.0030, +0.0016] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q12 | 10 | +0.0009 | [-0.0004, +0.0022] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q64 | 10 | +0.0002 | [-0.0018, +0.0022] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q4 | 10 | +0.0034 | [-0.0008, +0.0075] | 0.7857 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q8 | 10 | +0.0018 | [-0.0029, +0.0066] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q12 | 10 | -0.0001 | [-0.0032, +0.0031] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q64 | 10 | -0.0000 | [-0.0013, +0.0012] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q4 | 10 | +0.0062 | [-0.0064, +0.0189] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q8 | 10 | -0.0010 | [-0.0057, +0.0038] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q12 | 10 | +0.0004 | [-0.0009, +0.0018] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q64 | 10 | +0.0003 | [-0.0002, +0.0008] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q4 | 10 | +0.0042 | [+0.0001, +0.0083] | 0.3619 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q8 | 10 | +0.0018 | [-0.0034, +0.0070] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q12 | 10 | -0.0004 | [-0.0017, +0.0009] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q64 | 10 | -0.0010 | [-0.0025, +0.0005] | 1.0000 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q4 | 10 | +0.0100 | [-0.0053, +0.0253] | 0.6989 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q8 | 10 | -0.0070 | [-0.0138, -0.0002] | 0.3091 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q12 | 10 | -0.0003 | [-0.0102, +0.0097] | 1.0000 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q64 | 10 | -0.0118 | [-0.0264, +0.0028] | 0.6105 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q4 | 10 | +0.0013 | [-0.0075, +0.0101] | 1.0000 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q8 | 10 | -0.0029 | [-0.0142, +0.0084] | 1.0000 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q12 | 10 | -0.0052 | [-0.0120, +0.0016] | 0.6105 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q64 | 10 | -0.0120 | [-0.0223, -0.0017] | 0.2142 | tied |  |  |

| contrast | encoder | cell | seeds | test subjects | mean | patient-clustered 90% | patient-clustered 95% | 90% excludes 0 |
|---|---|---|---|---|---|---|---|---|
| fidT200w minus fidUw | medsiglip-448-v2 | q4 | 10 | 2308 | -0.0019 | [-0.0084, +0.0046] | [-0.0092, +0.0058] | no |
| fidT200w minus fidUw | rad-dino | q4 | 10 | 2320 | -0.0030 | [-0.0069, +0.0011] | [-0.0076, +0.0018] | no |
| fidT200w minus fidUw | medsiglip-448-v2 | q8 | 10 | 2308 | +0.0002 | [-0.0038, +0.0045] | [-0.0045, +0.0052] | no |
| fidT200w minus fidUw | rad-dino | q8 | 10 | 2320 | -0.0097 | [-0.0152, -0.0040] | [-0.0165, -0.0033] | below |
| fidT200w minus fidUw | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0046 | [-0.0095, +0.0004] | [-0.0105, +0.0013] | no |
| fidT200w minus fidUw | rad-dino | q12 | 10 | 2320 | -0.0045 | [-0.0097, +0.0009] | [-0.0109, +0.0019] | no |
| fidT200w minus fidUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0244 | [-0.0351, -0.0145] | [-0.0372, -0.0123] | below |
| fidT200w minus fidUw | rad-dino | q64 | 10 | 2320 | -0.0240 | [-0.0339, -0.0137] | [-0.0354, -0.0119] | below |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q4 | 10 | 2308 | +0.0028 | [-0.0033, +0.0091] | [-0.0046, +0.0101] | no |
| pqkT200w minus pqkUw | rad-dino | q4 | 10 | 2320 | +0.0005 | [-0.0040, +0.0049] | [-0.0047, +0.0060] | no |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0068 | [-0.0135, -0.0003] | [-0.0147, +0.0010] | below |
| pqkT200w minus pqkUw | rad-dino | q8 | 10 | 2320 | -0.0029 | [-0.0082, +0.0026] | [-0.0094, +0.0036] | no |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q12 | 10 | 2308 | +0.0002 | [-0.0054, +0.0056] | [-0.0064, +0.0066] | no |
| pqkT200w minus pqkUw | rad-dino | q12 | 10 | 2320 | -0.0048 | [-0.0105, +0.0006] | [-0.0115, +0.0016] | no |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0119 | [-0.0194, -0.0042] | [-0.0211, -0.0027] | below |
| pqkT200w minus pqkUw | rad-dino | q64 | 10 | 2320 | -0.0110 | [-0.0186, -0.0041] | [-0.0198, -0.0028] | below |

Tuning picks (share of runs at an edge of the grid; `n` rows are the T07c grid, `w` rows the wider grid; the RBF reference is the stored column of the same runs):

| method | q | runs | smallest scale picked | largest scale picked | smallest multiplier | largest multiplier | any edge | scale counts | multiplier counts |
|---|---|---|---|---|---|---|---|---|---|
| fidT200w | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:7 0.25:5 0.125:4 0.0625:1 |  |
| fidT200w | 8 | 20 | 0.00 | 0.20 |  |  | 0.20 | 1:4 0.5:4 0.25:7 0.125:4 0.0625:1 |  |
| fidT200w | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:4 0.25:3 0.125:10 |  |
| fidT200w | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 0.125:13 |  |
| fidUw | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:6 0.25:9 0.125:5 |  |
| fidUw | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:4 0.25:12 0.125:4 |  |
| fidUw | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:17 0.125:3 |  |
| fidUw | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:9 0.125:11 |  |
| fidT200n | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:7 0.25:6 0.125:4 |  |
| fidT200n | 8 | 20 | 0.00 | 0.20 |  |  | 0.20 | 1:4 0.5:4 0.25:7 0.125:5 |  |
| fidT200n | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:4 0.25:3 0.125:10 |  |
| fidT200n | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 0.125:13 |  |
| fidUn | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:6 0.25:9 0.125:5 |  |
| fidUn | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:4 0.25:12 0.125:4 |  |
| fidUn | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:17 0.125:3 |  |
| fidUn | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:9 0.125:11 |  |
| pqkT200w | 4 | 20 | 0.35 | 0.30 | 0.45 | 0.00 | 0.75 | 1:6 0.5:1 0.25:2 0.125:2 0.0625:2 0.03125:7 | 0.0625:9 0.125:3 0.25:4 0.5:1 1:1 2:2 |
| pqkT200w | 8 | 20 | 0.35 | 0.10 | 0.15 | 0.00 | 0.50 | 1:2 0.5:3 0.25:5 0.125:1 0.0625:2 0.03125:7 | 0.0625:3 0.125:5 0.25:4 0.5:5 1:2 4:1 |
| pqkT200w | 12 | 20 | 0.15 | 0.10 | 0.10 | 0.00 | 0.30 | 1:2 0.5:2 0.25:3 0.125:5 0.0625:5 0.03125:3 | 0.0625:2 0.125:6 0.25:9 0.5:3 |
| pqkT200w | 64 | 20 | 0.35 | 0.05 | 0.00 | 0.00 | 0.40 | 1:1 0.25:5 0.125:2 0.0625:5 0.03125:7 | 0.25:4 0.5:9 1:7 |
| pqkUw | 4 | 20 | 0.40 | 0.05 | 0.45 | 0.00 | 0.75 | 1:1 0.5:3 0.25:4 0.125:1 0.0625:3 0.03125:8 | 0.0625:9 0.125:3 0.25:2 0.5:3 1:2 2:1 |
| pqkUw | 8 | 20 | 0.45 | 0.05 | 0.05 | 0.00 | 0.50 | 1:1 0.5:4 0.25:4 0.0625:2 0.03125:9 | 0.0625:1 0.125:10 0.25:3 0.5:6 |
| pqkUw | 12 | 20 | 0.30 | 0.05 | 0.05 | 0.00 | 0.40 | 1:1 0.5:2 0.25:2 0.125:5 0.0625:4 0.03125:6 | 0.0625:1 0.125:4 0.25:11 0.5:4 |
| pqkUw | 64 | 20 | 0.60 | 0.00 | 0.00 | 0.00 | 0.60 | 0.5:3 0.25:1 0.125:1 0.0625:3 0.03125:12 | 0.125:2 0.25:4 0.5:5 1:9 |
| pqkT200n | 4 | 20 | 0.00 | 0.20 | 0.00 | 0.00 | 0.20 | 1:4 0.5:2 0.25:5 0.125:9 | 0.25:13 0.5:2 1:2 2:3 |
| pqkT200n | 8 | 20 | 0.00 | 0.15 | 0.00 | 0.00 | 0.15 | 1:3 0.5:3 0.25:5 0.125:9 | 0.25:10 0.5:7 1:2 4:1 |
| pqkT200n | 12 | 20 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 | 1:1 0.5:2 0.25:4 0.125:13 | 0.25:17 0.5:3 |
| pqkT200n | 64 | 20 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 | 1:1 0.25:5 0.125:14 | 0.25:4 0.5:9 1:7 |
| pqkUn | 4 | 20 | 0.00 | 0.15 | 0.00 | 0.00 | 0.15 | 1:3 0.5:3 0.25:3 0.125:11 | 0.25:12 0.5:3 1:3 2:1 4:1 |
| pqkUn | 8 | 20 | 0.00 | 0.10 | 0.00 | 0.00 | 0.10 | 1:2 0.5:4 0.25:2 0.125:12 | 0.25:13 0.5:6 1:1 |
| pqkUn | 12 | 20 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 | 1:1 0.5:3 0.25:3 0.125:13 | 0.25:15 0.5:5 |
| pqkUn | 64 | 20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.5:3 0.25:1 0.125:16 | 0.25:5 0.5:5 1:10 |
| rbf_cv (stored reference) | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:5 1/16:7 1/2:3 1/64:5 |  |
| rbf_cv (stored reference) | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:6 1:2 1/16:12 |  |
| rbf_cv (stored reference) | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:11 1/16:8 1/2:1 |  |
| rbf_cv (stored reference) | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 1:3 1/16:1 1/2:9 |  |
