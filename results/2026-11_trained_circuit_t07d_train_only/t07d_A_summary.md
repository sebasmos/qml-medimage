# T07d stage A: the stored T07c parameters (200 iterations) and the untrained control, both tuned on the wider grid (no training in this stage)

Runs: 80 of 80. Wider grid: angle scales 1 to 1/32 (T07c: 1 to 1/8); projected-kernel gamma multipliers 1/16 to 16 (T07c: 1/4 to 4). Same folds, same test rows, same class rule and Holm family as T07c (8 cells per contrast); the Holm p over the 16 cells of both kernel types is given beside it. Aggregates only.

**No reading: the validity check fails (the narrow-grid replicas differ from T07c beyond the amended rule).** Mechanical outcome, for information only: the q = 64 fidelity loss of T07c is NOT a grid artefact (trained minus untrained stays outside plus or minus 0.005 AUC for both encoders on the wider grid; class: medsiglip-448-v2 tied, rad-dino behind).

Trained (200 iterations) minus untrained on the wider grid, 16 cells: fidelity 0 ahead, 7 tied, 1 behind; projected 0 ahead, 8 tied, 0 behind. Trained minus the CV-tuned RBF, 16 cells: 0 ahead, 14 tied, 2 behind.

Validity, untrained controls on the T07c grid against T07c: mean absolute AUC difference 9.6e-06, largest 0.0002 over 140 entries (valid).
Validity, trained (200 iterations) on the T07c grid against T07c: mean absolute AUC difference 7.3e-05, largest 0.0082 over 140 entries (INVALID).

| contrast | encoder | cell | n | mean | 95% interval | Holm p (8 cells) | class | Holm p (16 cells) | class (16) |
|---|---|---|---|---|---|---|---|---|---|
| fidT200w minus fidUw | medsiglip-448-v2 | q4 | 10 | -0.0019 | [-0.0149, +0.0110] | 0.7422 | tied | 1.0000 | tied |
| fidT200w minus fidUw | medsiglip-448-v2 | q8 | 10 | -0.0040 | [-0.0072, -0.0008] | 0.1117 | tied | 0.2607 | tied |
| fidT200w minus fidUw | medsiglip-448-v2 | q12 | 10 | -0.0045 | [-0.0121, +0.0031] | 0.6387 | tied | 1.0000 | tied |
| fidT200w minus fidUw | medsiglip-448-v2 | q64 | 10 | -0.0244 | [-0.0411, -0.0077] | 0.0640 | tied | 0.1371 | tied |
| fidT200w minus fidUw | rad-dino | q4 | 10 | -0.0030 | [-0.0093, +0.0032] | 0.6387 | tied | 1.0000 | tied |
| fidT200w minus fidUw | rad-dino | q8 | 10 | -0.0064 | [-0.0117, -0.0011] | 0.1157 | tied | 0.3008 | tied |
| fidT200w minus fidUw | rad-dino | q12 | 10 | -0.0039 | [-0.0086, +0.0008] | 0.3709 | tied | 0.9273 | tied |
| fidT200w minus fidUw | rad-dino | q64 | 10 | -0.0353 | [-0.0540, -0.0165] | 0.0172 | behind | 0.0343 | behind |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0022 | [-0.0154, +0.0111] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0021 | [-0.0062, +0.0020] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0029 | [-0.0107, +0.0048] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0255 | [-0.0416, -0.0094] | 0.0410 | behind | 0.0880 | tied |
| fidT200w minus rbf_cv | rad-dino | q4 | 10 | -0.0010 | [-0.0081, +0.0061] | 1.0000 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | rad-dino | q8 | 10 | -0.0048 | [-0.0118, +0.0023] | 0.8017 | tied | 1.0000 | tied |
| fidT200w minus rbf_cv | rad-dino | q12 | 10 | -0.0045 | [-0.0098, +0.0009] | 0.5622 | tied | 0.9370 | tied |
| fidT200w minus rbf_cv | rad-dino | q64 | 10 | -0.0363 | [-0.0553, -0.0173] | 0.0153 | behind | 0.0306 | behind |
| fidT200w minus fid_cv | medsiglip-448-v2 | q4 | 10 | -0.0044 | [-0.0187, +0.0098] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | medsiglip-448-v2 | q8 | 10 | -0.0021 | [-0.0063, +0.0021] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | medsiglip-448-v2 | q12 | 10 | -0.0023 | [-0.0107, +0.0061] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | medsiglip-448-v2 | q64 | 10 | -0.0240 | [-0.0406, -0.0073] | 0.0693 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q4 | 10 | -0.0030 | [-0.0108, +0.0049] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q8 | 10 | -0.0033 | [-0.0098, +0.0031] | 1.0000 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q12 | 10 | -0.0045 | [-0.0102, +0.0011] | 0.6040 | tied |  |  |
| fidT200w minus fid_cv | rad-dino | q64 | 10 | -0.0337 | [-0.0533, -0.0140] | 0.0303 | behind |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0002 | [-0.0012, +0.0008] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0019 | [-0.0018, +0.0056] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q12 | 10 | +0.0016 | [-0.0011, +0.0043] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0011 | [-0.0035, +0.0013] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q4 | 10 | +0.0020 | [-0.0009, +0.0050] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q8 | 10 | +0.0016 | [-0.0014, +0.0046] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q12 | 10 | -0.0006 | [-0.0025, +0.0014] | 1.0000 | tied |  |  |
| fidUw minus rbf_cv | rad-dino | q64 | 10 | -0.0011 | [-0.0042, +0.0021] | 1.0000 | tied |  |  |
| fidT200w minus fidT200n | medsiglip-448-v2 | q4 | 10 | -0.0004 | [-0.0014, +0.0006] | 1.0000 | tied |  |  |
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
| fidT200n minus fidUn | medsiglip-448-v2 | q4 | 10 | -0.0015 | [-0.0144, +0.0114] | 0.7973 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q8 | 10 | -0.0040 | [-0.0072, -0.0008] | 0.1117 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q12 | 10 | -0.0045 | [-0.0121, +0.0031] | 0.6387 | tied |  |  |
| fidT200n minus fidUn | medsiglip-448-v2 | q64 | 10 | -0.0244 | [-0.0411, -0.0077] | 0.0640 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q4 | 10 | -0.0030 | [-0.0093, +0.0032] | 0.6387 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q8 | 10 | -0.0058 | [-0.0115, -0.0000] | 0.2495 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q12 | 10 | -0.0039 | [-0.0086, +0.0008] | 0.3709 | tied |  |  |
| fidT200n minus fidUn | rad-dino | q64 | 10 | -0.0353 | [-0.0540, -0.0165] | 0.0172 | behind |  |  |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q4 | 10 | +0.0026 | [-0.0047, +0.0099] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q8 | 10 | -0.0044 | [-0.0104, +0.0016] | 0.7801 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q12 | 10 | -0.0031 | [-0.0136, +0.0074] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q64 | 10 | -0.0146 | [-0.0313, +0.0021] | 0.5601 | tied | 0.8801 | tied |
| pqkT200w minus pqkUw | rad-dino | q4 | 10 | -0.0028 | [-0.0164, +0.0108] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q8 | 10 | -0.0062 | [-0.0147, +0.0024] | 0.7801 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q12 | 10 | -0.0048 | [-0.0130, +0.0034] | 0.8590 | tied | 1.0000 | tied |
| pqkT200w minus pqkUw | rad-dino | q64 | 10 | -0.0158 | [-0.0290, -0.0027] | 0.1870 | tied | 0.3008 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q4 | 10 | +0.0012 | [-0.0066, +0.0091] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0050 | [-0.0114, +0.0013] | 0.4224 | tied | 0.9504 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0032 | [-0.0141, +0.0077] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0158 | [-0.0326, +0.0010] | 0.4014 | tied | 0.7472 | tied |
| pqkT200w minus rbf_cv | rad-dino | q4 | 10 | -0.0051 | [-0.0173, +0.0071] | 1.0000 | tied | 1.0000 | tied |
| pqkT200w minus rbf_cv | rad-dino | q8 | 10 | -0.0076 | [-0.0157, +0.0005] | 0.4014 | tied | 0.7472 | tied |
| pqkT200w minus rbf_cv | rad-dino | q12 | 10 | -0.0086 | [-0.0174, +0.0003] | 0.4014 | tied | 0.7454 | tied |
| pqkT200w minus rbf_cv | rad-dino | q64 | 10 | -0.0174 | [-0.0294, -0.0054] | 0.0753 | tied | 0.1318 | tied |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q4 | 10 | +0.0071 | [-0.0049, +0.0192] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q8 | 10 | -0.0042 | [-0.0107, +0.0023] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q12 | 10 | -0.0012 | [-0.0143, +0.0120] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | medsiglip-448-v2 | q64 | 10 | -0.0152 | [-0.0320, +0.0017] | 0.5025 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q4 | 10 | -0.0028 | [-0.0188, +0.0133] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q8 | 10 | -0.0035 | [-0.0131, +0.0061] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q12 | 10 | -0.0026 | [-0.0133, +0.0081] | 1.0000 | tied |  |  |
| pqkT200w minus pqk_cv | rad-dino | q64 | 10 | -0.0153 | [-0.0302, -0.0003] | 0.3731 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0014 | [-0.0054, +0.0027] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0006 | [-0.0029, +0.0017] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0001 | [-0.0027, +0.0025] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0012 | [-0.0028, +0.0004] | 0.8608 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q4 | 10 | -0.0023 | [-0.0086, +0.0041] | 1.0000 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q8 | 10 | -0.0015 | [-0.0033, +0.0004] | 0.8608 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q12 | 10 | -0.0037 | [-0.0092, +0.0018] | 0.8608 | tied |  |  |
| pqkUw minus rbf_cv | rad-dino | q64 | 10 | -0.0016 | [-0.0036, +0.0004] | 0.8608 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q4 | 10 | -0.0012 | [-0.0077, +0.0053] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q8 | 10 | -0.0014 | [-0.0034, +0.0005] | 0.9898 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q12 | 10 | +0.0019 | [-0.0012, +0.0049] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | medsiglip-448-v2 | q64 | 10 | -0.0003 | [-0.0012, +0.0007] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q4 | 10 | +0.0029 | [-0.0010, +0.0067] | 0.9898 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q8 | 10 | +0.0023 | [-0.0044, +0.0090] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q12 | 10 | +0.0002 | [-0.0028, +0.0032] | 1.0000 | tied |  |  |
| pqkT200w minus pqkT200n | rad-dino | q64 | 10 | +0.0001 | [-0.0005, +0.0007] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q4 | 10 | +0.0062 | [-0.0065, +0.0189] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q8 | 10 | -0.0015 | [-0.0067, +0.0037] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q12 | 10 | +0.0006 | [-0.0007, +0.0020] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | medsiglip-448-v2 | q64 | 10 | +0.0002 | [-0.0003, +0.0006] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q4 | 10 | +0.0041 | [-0.0000, +0.0082] | 0.4087 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q8 | 10 | +0.0020 | [-0.0034, +0.0074] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q12 | 10 | -0.0004 | [-0.0015, +0.0007] | 1.0000 | tied |  |  |
| pqkUw minus pqkUn | rad-dino | q64 | 10 | -0.0016 | [-0.0034, +0.0003] | 0.6186 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q4 | 10 | +0.0100 | [-0.0053, +0.0253] | 0.6909 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q8 | 10 | -0.0045 | [-0.0103, +0.0013] | 0.6881 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q12 | 10 | -0.0043 | [-0.0137, +0.0050] | 0.8458 | tied |  |  |
| pqkT200n minus pqkUn | medsiglip-448-v2 | q64 | 10 | -0.0141 | [-0.0313, +0.0030] | 0.6620 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q4 | 10 | -0.0016 | [-0.0154, +0.0123] | 0.8458 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q8 | 10 | -0.0065 | [-0.0192, +0.0063] | 0.8458 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q12 | 10 | -0.0055 | [-0.0126, +0.0017] | 0.6881 | tied |  |  |
| pqkT200n minus pqkUn | rad-dino | q64 | 10 | -0.0175 | [-0.0301, -0.0049] | 0.0953 | tied |  |  |

| contrast | encoder | cell | seeds | test subjects | mean | patient-clustered 90% | patient-clustered 95% | 90% excludes 0 |
|---|---|---|---|---|---|---|---|---|
| fidT200w minus fidUw | medsiglip-448-v2 | q4 | 10 | 2308 | -0.0019 | [-0.0084, +0.0046] | [-0.0093, +0.0058] | no |
| fidT200w minus fidUw | rad-dino | q4 | 10 | 2320 | -0.0030 | [-0.0070, +0.0009] | [-0.0077, +0.0016] | no |
| fidT200w minus fidUw | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0040 | [-0.0083, +0.0007] | [-0.0091, +0.0015] | no |
| fidT200w minus fidUw | rad-dino | q8 | 10 | 2320 | -0.0064 | [-0.0116, -0.0008] | [-0.0127, +0.0002] | below |
| fidT200w minus fidUw | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0045 | [-0.0100, +0.0008] | [-0.0110, +0.0017] | no |
| fidT200w minus fidUw | rad-dino | q12 | 10 | 2320 | -0.0039 | [-0.0094, +0.0016] | [-0.0106, +0.0025] | no |
| fidT200w minus fidUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0244 | [-0.0350, -0.0142] | [-0.0374, -0.0123] | below |
| fidT200w minus fidUw | rad-dino | q64 | 10 | 2320 | -0.0353 | [-0.0460, -0.0243] | [-0.0485, -0.0223] | below |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q4 | 10 | 2308 | +0.0026 | [-0.0037, +0.0089] | [-0.0049, +0.0098] | no |
| pqkT200w minus pqkUw | rad-dino | q4 | 10 | 2320 | -0.0028 | [-0.0082, +0.0028] | [-0.0093, +0.0037] | no |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0044 | [-0.0095, +0.0003] | [-0.0104, +0.0013] | no |
| pqkT200w minus pqkUw | rad-dino | q8 | 10 | 2320 | -0.0062 | [-0.0118, -0.0004] | [-0.0128, +0.0008] | below |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0031 | [-0.0082, +0.0022] | [-0.0092, +0.0031] | no |
| pqkT200w minus pqkUw | rad-dino | q12 | 10 | 2320 | -0.0048 | [-0.0112, +0.0014] | [-0.0122, +0.0025] | no |
| pqkT200w minus pqkUw | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0146 | [-0.0235, -0.0057] | [-0.0257, -0.0041] | below |
| pqkT200w minus pqkUw | rad-dino | q64 | 10 | 2320 | -0.0158 | [-0.0241, -0.0080] | [-0.0253, -0.0066] | below |

Tuning picks (share of runs at an edge of the grid; `n` rows are the T07c grid, `w` rows the wider grid; the RBF reference is the stored column of the same runs):

| method | q | runs | smallest scale picked | largest scale picked | smallest multiplier | largest multiplier | any edge | scale counts | multiplier counts |
|---|---|---|---|---|---|---|---|---|---|
| fidT200w | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:7 0.25:5 0.125:4 0.0625:1 |  |
| fidT200w | 8 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:5 0.25:4 0.125:7 0.0625:1 |  |
| fidT200w | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:6 0.25:2 0.125:9 |  |
| fidT200w | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:1 0.25:4 0.125:15 |  |
| fidUw | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:6 0.25:9 0.125:5 |  |
| fidUw | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:4 0.25:12 0.125:4 |  |
| fidUw | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:17 0.125:3 |  |
| fidUw | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 0.125:13 |  |
| fidT200n | 4 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:7 0.25:6 0.125:4 |  |
| fidT200n | 8 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:5 0.25:4 0.125:8 |  |
| fidT200n | 12 | 20 | 0.00 | 0.15 |  |  | 0.15 | 1:3 0.5:6 0.25:2 0.125:9 |  |
| fidT200n | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:1 0.25:4 0.125:15 |  |
| fidUn | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:6 0.25:9 0.125:5 |  |
| fidUn | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.5:4 0.25:12 0.125:4 |  |
| fidUn | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:17 0.125:3 |  |
| fidUn | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:7 0.125:13 |  |
| pqkT200w | 4 | 20 | 0.20 | 0.30 | 0.40 | 0.00 | 0.65 | 1:6 0.5:2 0.25:3 0.125:2 0.0625:3 0.03125:4 | 0.0625:8 0.125:4 0.25:2 0.5:2 1:1 2:2 4:1 |
| pqkT200w | 8 | 20 | 0.40 | 0.10 | 0.15 | 0.00 | 0.55 | 1:2 0.5:2 0.25:3 0.125:4 0.0625:1 0.03125:8 | 0.0625:3 0.125:4 0.25:6 0.5:4 1:3 |
| pqkT200w | 12 | 20 | 0.10 | 0.05 | 0.05 | 0.00 | 0.20 | 1:1 0.5:5 0.25:2 0.125:6 0.0625:4 0.03125:2 | 0.0625:1 0.125:9 0.25:6 0.5:3 1:1 |
| pqkT200w | 64 | 20 | 0.20 | 0.15 | 0.05 | 0.00 | 0.35 | 1:3 0.5:1 0.25:6 0.125:3 0.0625:3 0.03125:4 | 0.0625:1 0.25:3 0.5:14 1:1 4:1 |
| pqkUw | 4 | 20 | 0.50 | 0.05 | 0.45 | 0.00 | 0.75 | 1:1 0.5:3 0.25:4 0.125:1 0.0625:1 0.03125:10 | 0.0625:9 0.125:3 0.25:2 0.5:3 1:2 2:1 |
| pqkUw | 8 | 20 | 0.35 | 0.05 | 0.10 | 0.00 | 0.50 | 1:1 0.5:4 0.25:4 0.0625:4 0.03125:7 | 0.0625:2 0.125:9 0.25:3 0.5:6 |
| pqkUw | 12 | 20 | 0.35 | 0.05 | 0.05 | 0.00 | 0.45 | 1:1 0.5:3 0.25:2 0.125:5 0.0625:2 0.03125:7 | 0.0625:1 0.125:4 0.25:9 0.5:6 |
| pqkUw | 64 | 20 | 0.65 | 0.00 | 0.00 | 0.00 | 0.65 | 0.5:3 0.25:1 0.125:2 0.0625:1 0.03125:13 | 0.125:2 0.25:4 0.5:5 1:9 |
| pqkT200n | 4 | 20 | 0.00 | 0.20 | 0.00 | 0.00 | 0.20 | 1:4 0.5:3 0.25:5 0.125:8 | 0.25:12 0.5:2 1:2 2:3 4:1 |
| pqkT200n | 8 | 20 | 0.00 | 0.15 | 0.00 | 0.00 | 0.15 | 1:3 0.5:4 0.25:2 0.125:11 | 0.25:11 0.5:5 1:4 |
| pqkT200n | 12 | 20 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 | 1:1 0.5:6 0.25:3 0.125:10 | 0.25:15 0.5:3 1:2 |
| pqkT200n | 64 | 20 | 0.00 | 0.15 | 0.00 | 0.00 | 0.15 | 1:3 0.5:1 0.25:6 0.125:10 | 0.25:3 0.5:15 1:1 4:1 |
| pqkUn | 4 | 20 | 0.00 | 0.15 | 0.00 | 0.00 | 0.15 | 1:3 0.5:3 0.25:3 0.125:11 | 0.25:12 0.5:3 1:3 2:1 4:1 |
| pqkUn | 8 | 20 | 0.00 | 0.10 | 0.00 | 0.00 | 0.10 | 1:2 0.5:4 0.25:2 0.125:12 | 0.25:13 0.5:6 1:1 |
| pqkUn | 12 | 20 | 0.00 | 0.05 | 0.00 | 0.00 | 0.05 | 1:1 0.5:4 0.25:3 0.125:12 | 0.25:13 0.5:7 |
| pqkUn | 64 | 20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.5:3 0.25:1 0.125:16 | 0.25:4 0.5:6 1:10 |
| rbf_cv (stored TO reference) | 4 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:5 1/16:7 1/2:3 1/64:5 |  |
| rbf_cv (stored TO reference) | 8 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:6 1:2 1/16:12 |  |
| rbf_cv (stored TO reference) | 12 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:11 1/16:8 1/2:1 |  |
| rbf_cv (stored TO reference) | 64 | 20 | 0.00 | 0.00 |  |  | 0.00 | 0.25:8 1:3 1/16:1 1/2:8 |  |
