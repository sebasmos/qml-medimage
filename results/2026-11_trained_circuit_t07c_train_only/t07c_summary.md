# T07c train-only summary: calibrated trainable circuit (200 iterations, TO unclipped MinMax, post hoc)

Runs: 80 of 80 (q that reached Stage 2: 4, 8, 12, 64; 2 encoders x seeds 0 to 9). Reference arms (rbf_cv, fid_cv, pqk_cv) loaded from verified TO parts_m22b. Aggregates only.

**Reading: the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: fidelity q4, fidelity q8, fidelity q12, projected q4, projected q8, projected q12, projected q64.**

**TO vs T overall verdict: CHANGED** (Reading: CHANGED; primary changed: 4/32; tab_trained_circuit_2 changed: 0/32; all cells changed: 8/64).

Trained minus untrained (16 cells): {'ahead': 0, 'tied': 14, 'behind': 0}; trained minus rbf_cv (16 cells): {'ahead': 0, 'tied': 14, 'behind': 0}.

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| fidT minus fidU | medsiglip-448-v2 | q4 | 10 | -0.0015 | [-0.0144, +0.0114] | tied |
| fidT minus fidU | medsiglip-448-v2 | q8 | 10 | -0.0040 | [-0.0072, -0.0008] | tied |
| fidT minus fidU | medsiglip-448-v2 | q12 | 10 | -0.0045 | [-0.0121, +0.0031] | tied |
| fidT minus fidU | rad-dino | q4 | 10 | -0.0030 | [-0.0093, +0.0032] | tied |
| fidT minus fidU | rad-dino | q8 | 10 | -0.0058 | [-0.0115, -0.0000] | tied |
| fidT minus fidU | rad-dino | q12 | 10 | -0.0039 | [-0.0086, +0.0008] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0017 | [-0.0149, +0.0114] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0021 | [-0.0062, +0.0020] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0029 | [-0.0107, +0.0048] | tied |
| fidT minus rbf_cv | rad-dino | q4 | 10 | -0.0010 | [-0.0081, +0.0061] | tied |
| fidT minus rbf_cv | rad-dino | q8 | 10 | -0.0042 | [-0.0114, +0.0031] | tied |
| fidT minus rbf_cv | rad-dino | q12 | 10 | -0.0045 | [-0.0099, +0.0009] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q4 | 10 | -0.0040 | [-0.0181, +0.0101] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q8 | 10 | -0.0021 | [-0.0063, +0.0021] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q12 | 10 | -0.0023 | [-0.0107, +0.0061] | tied |
| fidT minus fid_cv | rad-dino | q4 | 10 | -0.0030 | [-0.0108, +0.0049] | tied |
| fidT minus fid_cv | rad-dino | q8 | 10 | -0.0027 | [-0.0094, +0.0040] | tied |
| fidT minus fid_cv | rad-dino | q12 | 10 | -0.0045 | [-0.0102, +0.0011] | tied |
| fidU minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0002 | [-0.0012, +0.0008] | tied |
| fidU minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0019 | [-0.0018, +0.0056] | tied |
| fidU minus rbf_cv | medsiglip-448-v2 | q12 | 10 | +0.0016 | [-0.0011, +0.0043] | tied |
| fidU minus rbf_cv | rad-dino | q4 | 10 | +0.0020 | [-0.0009, +0.0050] | tied |
| fidU minus rbf_cv | rad-dino | q8 | 10 | +0.0016 | [-0.0014, +0.0046] | tied |
| fidU minus rbf_cv | rad-dino | q12 | 10 | -0.0006 | [-0.0025, +0.0014] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q4 | 10 | +0.0100 | [-0.0053, +0.0253] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q8 | 10 | -0.0045 | [-0.0103, +0.0013] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q12 | 10 | -0.0043 | [-0.0137, +0.0050] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q64 | 10 | -0.0141 | [-0.0312, +0.0030] | tied |
| pqkT minus pqkU | rad-dino | q4 | 10 | -0.0016 | [-0.0154, +0.0123] | tied |
| pqkT minus pqkU | rad-dino | q8 | 10 | -0.0065 | [-0.0192, +0.0063] | tied |
| pqkT minus pqkU | rad-dino | q12 | 10 | -0.0054 | [-0.0126, +0.0017] | tied |
| pqkT minus pqkU | rad-dino | q64 | 10 | -0.0183 | [-0.0309, -0.0057] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q4 | 10 | +0.0024 | [-0.0049, +0.0098] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0036 | [-0.0106, +0.0034] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0050 | [-0.0142, +0.0042] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0155 | [-0.0328, +0.0017] | tied |
| pqkT minus rbf_cv | rad-dino | q4 | 10 | -0.0080 | [-0.0191, +0.0032] | tied |
| pqkT minus rbf_cv | rad-dino | q8 | 10 | -0.0099 | [-0.0213, +0.0014] | tied |
| pqkT minus rbf_cv | rad-dino | q12 | 10 | -0.0088 | [-0.0170, -0.0006] | tied |
| pqkT minus rbf_cv | rad-dino | q64 | 10 | -0.0184 | [-0.0305, -0.0063] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q4 | 10 | +0.0083 | [-0.0033, +0.0200] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q8 | 10 | -0.0027 | [-0.0094, +0.0039] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q12 | 10 | -0.0030 | [-0.0146, +0.0086] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q64 | 10 | -0.0149 | [-0.0322, +0.0024] | tied |
| pqkT minus pqk_cv | rad-dino | q4 | 10 | -0.0056 | [-0.0211, +0.0099] | tied |
| pqkT minus pqk_cv | rad-dino | q8 | 10 | -0.0058 | [-0.0165, +0.0049] | tied |
| pqkT minus pqk_cv | rad-dino | q12 | 10 | -0.0029 | [-0.0128, +0.0071] | tied |
| pqkT minus pqk_cv | rad-dino | q64 | 10 | -0.0162 | [-0.0311, -0.0013] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0076 | [-0.0199, +0.0048] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0009 | [-0.0049, +0.0067] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0007 | [-0.0036, +0.0022] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0014 | [-0.0033, +0.0005] | tied |
| pqkU minus rbf_cv | rad-dino | q4 | 10 | -0.0064 | [-0.0132, +0.0004] | tied |
| pqkU minus rbf_cv | rad-dino | q8 | 10 | -0.0035 | [-0.0089, +0.0020] | tied |
| pqkU minus rbf_cv | rad-dino | q12 | 10 | -0.0034 | [-0.0092, +0.0025] | tied |
| pqkU minus rbf_cv | rad-dino | q64 | 10 | -0.0001 | [-0.0021, +0.0020] | tied |

| kernel | encoder | cell | seeds | test subjects | mean trained minus untrained | patient-clustered 90% | patient-clustered 95% | above 0 (90%) |
|---|---|---|---|---|---|---|---|---|
| fidelity | medsiglip-448-v2 | q4 | 10 | 2308 | -0.0015 | [-0.0079, +0.0049] | [-0.0088, +0.0061] | no |
| fidelity | rad-dino | q4 | 10 | 2320 | -0.0030 | [-0.0070, +0.0009] | [-0.0077, +0.0016] | no |
| fidelity | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0040 | [-0.0083, +0.0007] | [-0.0091, +0.0015] | no |
| fidelity | rad-dino | q8 | 10 | 2320 | -0.0058 | [-0.0111, -0.0002] | [-0.0122, +0.0008] | no |
| fidelity | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0045 | [-0.0100, +0.0008] | [-0.0110, +0.0017] | no |
| fidelity | rad-dino | q12 | 10 | 2320 | -0.0039 | [-0.0094, +0.0016] | [-0.0107, +0.0026] | no |
| projected | medsiglip-448-v2 | q4 | 10 | 2308 | +0.0100 | [+0.0025, +0.0174] | [+0.0007, +0.0188] | yes |
| projected | rad-dino | q4 | 10 | 2320 | -0.0016 | [-0.0073, +0.0041] | [-0.0085, +0.0053] | no |
| projected | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0045 | [-0.0093, +0.0002] | [-0.0104, +0.0012] | no |
| projected | rad-dino | q8 | 10 | 2320 | -0.0065 | [-0.0124, -0.0004] | [-0.0133, +0.0011] | no |
| projected | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0043 | [-0.0097, +0.0011] | [-0.0108, +0.0024] | no |
| projected | rad-dino | q12 | 10 | 2320 | -0.0054 | [-0.0116, +0.0005] | [-0.0125, +0.0018] | no |
| projected | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0141 | [-0.0228, -0.0054] | [-0.0253, -0.0040] | no |
| projected | rad-dino | q64 | 10 | 2320 | -0.0183 | [-0.0263, -0.0108] | [-0.0280, -0.0093] | no |

| kernel | q | gain | runs | median norm | scale part | offset part | median max abs | median start kta | median kta gain | median kept iter | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fidelity | 4 | 0.8 | 20 | 2.948 | 1.219 | 2.666 | 1.994 | +0.0505 | +0.0417 | 200 | yes |
| fidelity | 8 | 0.8 | 20 | 4.654 | 2.704 | 3.673 | 2.393 | +0.0487 | +0.0403 | 200 | yes |
| fidelity | 12 | 0.8 | 20 | 5.922 | 3.392 | 4.371 | 2.558 | +0.0563 | +0.0367 | 200 | yes |
| projected | 4 | 0.8 | 20 | 2.921 | 1.480 | 2.303 | 1.776 | +0.0529 | +0.0307 | 200 | yes |
| projected | 8 | 0.8 | 20 | 4.133 | 2.671 | 2.957 | 2.172 | +0.0518 | +0.0342 | 200 | yes |
| projected | 12 | 0.8 | 20 | 5.946 | 3.724 | 4.434 | 2.483 | +0.0536 | +0.0431 | 200 | yes |
| projected | 64 | 0.8 | 20 | 14.612 | 9.994 | 10.037 | 3.391 | +0.0510 | +0.0390 | 200 | yes |
