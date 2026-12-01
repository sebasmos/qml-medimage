# Noise model at 8 qubits on every training row with train-only MinMax scaling (summary, post hoc)

- **Units:** `20/20` (`n_train = 1895..1897`, `n_test = 237..238`).
- **Folder verdict vs stored T (`results/2026-11_noise_v3_all_rows`):** **`CHANGED`** (`changed = 2/52`).
- **Angle range (`q = 8`):** `14/20` units have test rows outside `[-1, 1]` (`25` test rows total, `max_abs_test_angle = 1.1924`, unclipped).
- **Clean-export 10% check:** **`VERDICTS REPRODUCED, TOLERANCE EXCEEDED`** (`diff_nodes = 2/2`, `max_mean_abs_diff_f1 = 0.000000` <= `0.0042`, `max_kern = 4.095e-09`)

## N1: device arm (`4,096` shots, `psd`) vs noiseless exact kernel (`base` level)

| metric | cell | level | TO delta [t 90% CI] | T delta [t 90% CI] | TO - T | TO seed range | TO Holm p | T Holm p | reading (TO / T) | status |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | RAD-DINO q 8 | base | -0.0093 [-0.0175, -0.0012] | -0.0059 [-0.0159, +0.0042] | -0.0035 | -0.0255 to +0.0110 | 0.148 | 0.617 | unchanged within 0.02 / unchanged within 0.02 | SAME |
| F1 | MedSigLIP q 8 | base | -0.0017 [-0.0088, +0.0054] | -0.0016 [-0.0089, +0.0057] | -0.0001 | -0.0245 to +0.0203 | 0.660 | 0.639 | unchanged within 0.02 / unchanged within 0.02 | SAME |
| AUC | RAD-DINO q 8 | base | -0.0097 [-0.0118, -0.0075] | -0.0095 [-0.0127, -0.0062] | -0.0002 | -0.0143 to -0.0044 | 0.004 | 0.004 | unchanged within 0.02 / unchanged within 0.02 | SAME |
| AUC | MedSigLIP q 8 | base | -0.0042 [-0.0070, -0.0014] | -0.0053 [-0.0082, -0.0025] | +0.0011 | -0.0101 to +0.0059 | 0.029 | 0.016 | unchanged within 0.02 / unchanged within 0.02 | SAME |

## N2: quantum minus tuned RBF (`test_f1`)

| cell | level | TO q F1 | TO RBF F1 | TO delta [t 90% CI] | T delta [t 90% CI] | TO - T | TO seed range | TO Holm p | reading (TO / T) | status |
|---|---|---|---|---|---|---|---|---|---|---|
| RAD-DINO q 8 | noiseless (exact) | 0.5390 | 0.5314 | +0.0077 [-0.0026, +0.0179] | +0.0090 [-0.0002, +0.0182] | -0.0014 | -0.0177 to +0.0285 | 0.410 | no detectable difference / no detectable difference | SAME |
| MedSigLIP q 8 | noiseless (exact) | 0.5223 | 0.5305 | -0.0082 [-0.0197, +0.0033] | -0.0071 [-0.0188, +0.0046] | -0.0011 | -0.0413 to +0.0281 | 0.410 | no detectable difference / no detectable difference | SAME |
| RAD-DINO q 8 | base (4,096 shots, psd) | 0.5297 | 0.5314 | -0.0017 [-0.0122, +0.0088] | +0.0031 [-0.0082, +0.0145] | -0.0048 | -0.0432 to +0.0248 | 0.797 | no detectable difference / no detectable difference | SAME |
| MedSigLIP q 8 | base (4,096 shots, psd) | 0.5206 | 0.5305 | -0.0099 [-0.0225, +0.0027] | -0.0087 [-0.0217, +0.0042] | -0.0012 | -0.0350 to +0.0332 | 0.359 | no detectable difference / no detectable difference | SAME |

