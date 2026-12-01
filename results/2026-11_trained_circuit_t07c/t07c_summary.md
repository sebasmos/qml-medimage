# T07c summary: the trainable circuit with a calibrated SPSA schedule of 200 iterations (reading of RUNBOOK.md, fixed before any run)

Runs: 80 of 80 (q that reached stage 2: 4, 8, 12, 64; 2 encoders x seeds 0 to 9). Standard class per contrast: ahead if the mean over the seeds is at least +0.002 AUC, the paired-t 95 percent lower bound is above 0 and the Holm p (over the cells of that contrast) is below 0.05; behind is the mirror; tied otherwise. The seeds share test rows, so the seed-level interval is anti-conservative; the patient-clustered 90 percent interval is given for trained minus untrained. Aggregates only.

**Reading: the trained circuit moves and still ties (no cell ahead of the untrained control or of the tuned RBF after Holm); the negative result is stated for: fidelity q4, fidelity q8, fidelity q12, fidelity q64, projected q4, projected q8, projected q12, projected q64.**

Training lowers the test AUC (trained behind untrained) in: fidelity medsiglip-448-v2 q64; fidelity rad-dino q64.

Trained kernel behind the tuned RBF in: fidelity medsiglip-448-v2 q64; fidelity rad-dino q64.

Validity (untrained controls against T07b, seeds 0 to 4, amended rule): mean absolute AUC difference 2.6e-05, largest 0.0002 over 80 entries (valid).

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| fidT minus fidU | medsiglip-448-v2 | q4 | 10 | -0.0014 | [-0.0143, +0.0114] | tied |
| fidT minus fidU | medsiglip-448-v2 | q8 | 10 | +0.0002 | [-0.0027, +0.0032] | tied |
| fidT minus fidU | medsiglip-448-v2 | q12 | 10 | -0.0046 | [-0.0129, +0.0037] | tied |
| fidT minus fidU | medsiglip-448-v2 | q64 | 10 | -0.0244 | [-0.0381, -0.0108] | behind |
| fidT minus fidU | rad-dino | q4 | 10 | -0.0030 | [-0.0092, +0.0033] | tied |
| fidT minus fidU | rad-dino | q8 | 10 | -0.0091 | [-0.0157, -0.0026] | tied |
| fidT minus fidU | rad-dino | q12 | 10 | -0.0046 | [-0.0092, +0.0001] | tied |
| fidT minus fidU | rad-dino | q64 | 10 | -0.0240 | [-0.0373, -0.0108] | behind |
| fidT minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0016 | [-0.0147, +0.0114] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0023 | [-0.0016, +0.0063] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0029 | [-0.0108, +0.0051] | tied |
| fidT minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0269 | [-0.0409, -0.0129] | behind |
| fidT minus rbf_cv | rad-dino | q4 | 10 | -0.0009 | [-0.0080, +0.0062] | tied |
| fidT minus rbf_cv | rad-dino | q8 | 10 | -0.0074 | [-0.0145, -0.0004] | tied |
| fidT minus rbf_cv | rad-dino | q12 | 10 | -0.0052 | [-0.0106, +0.0002] | tied |
| fidT minus rbf_cv | rad-dino | q64 | 10 | -0.0252 | [-0.0370, -0.0134] | behind |
| fidT minus fid_cv | medsiglip-448-v2 | q4 | 10 | -0.0038 | [-0.0178, +0.0102] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q8 | 10 | +0.0023 | [-0.0018, +0.0063] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q12 | 10 | -0.0022 | [-0.0109, +0.0065] | tied |
| fidT minus fid_cv | medsiglip-448-v2 | q64 | 10 | -0.0279 | [-0.0433, -0.0125] | behind |
| fidT minus fid_cv | rad-dino | q4 | 10 | -0.0030 | [-0.0109, +0.0050] | tied |
| fidT minus fid_cv | rad-dino | q8 | 10 | -0.0060 | [-0.0132, +0.0012] | tied |
| fidT minus fid_cv | rad-dino | q12 | 10 | -0.0051 | [-0.0109, +0.0007] | tied |
| fidT minus fid_cv | rad-dino | q64 | 10 | -0.0226 | [-0.0361, -0.0090] | behind |
| fidU minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0002 | [-0.0012, +0.0007] | tied |
| fidU minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0021 | [-0.0016, +0.0058] | tied |
| fidU minus rbf_cv | medsiglip-448-v2 | q12 | 10 | +0.0017 | [-0.0012, +0.0046] | tied |
| fidU minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0025 | [-0.0049, -0.0001] | tied |
| fidU minus rbf_cv | rad-dino | q4 | 10 | +0.0020 | [-0.0010, +0.0051] | tied |
| fidU minus rbf_cv | rad-dino | q8 | 10 | +0.0017 | [-0.0014, +0.0048] | tied |
| fidU minus rbf_cv | rad-dino | q12 | 10 | -0.0006 | [-0.0025, +0.0013] | tied |
| fidU minus rbf_cv | rad-dino | q64 | 10 | -0.0011 | [-0.0043, +0.0020] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q4 | 10 | +0.0099 | [-0.0055, +0.0253] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q8 | 10 | -0.0071 | [-0.0139, -0.0003] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q12 | 10 | -0.0003 | [-0.0103, +0.0097] | tied |
| pqkT minus pqkU | medsiglip-448-v2 | q64 | 10 | -0.0117 | [-0.0263, +0.0028] | tied |
| pqkT minus pqkU | rad-dino | q4 | 10 | +0.0012 | [-0.0076, +0.0100] | tied |
| pqkT minus pqkU | rad-dino | q8 | 10 | -0.0029 | [-0.0143, +0.0084] | tied |
| pqkT minus pqkU | rad-dino | q12 | 10 | -0.0052 | [-0.0120, +0.0016] | tied |
| pqkT minus pqkU | rad-dino | q64 | 10 | -0.0120 | [-0.0223, -0.0017] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q4 | 10 | +0.0023 | [-0.0053, +0.0098] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q8 | 10 | -0.0063 | [-0.0136, +0.0009] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0008 | [-0.0108, +0.0093] | tied |
| pqkT minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0132 | [-0.0278, +0.0015] | tied |
| pqkT minus rbf_cv | rad-dino | q4 | 10 | -0.0052 | [-0.0110, +0.0005] | tied |
| pqkT minus rbf_cv | rad-dino | q8 | 10 | -0.0063 | [-0.0143, +0.0017] | tied |
| pqkT minus rbf_cv | rad-dino | q12 | 10 | -0.0081 | [-0.0142, -0.0019] | tied |
| pqkT minus rbf_cv | rad-dino | q64 | 10 | -0.0126 | [-0.0231, -0.0020] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q4 | 10 | +0.0074 | [-0.0046, +0.0194] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q8 | 10 | -0.0056 | [-0.0131, +0.0018] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q12 | 10 | +0.0017 | [-0.0099, +0.0133] | tied |
| pqkT minus pqk_cv | medsiglip-448-v2 | q64 | 10 | -0.0133 | [-0.0271, +0.0006] | tied |
| pqkT minus pqk_cv | rad-dino | q4 | 10 | -0.0029 | [-0.0129, +0.0071] | tied |
| pqkT minus pqk_cv | rad-dino | q8 | 10 | -0.0023 | [-0.0137, +0.0091] | tied |
| pqkT minus pqk_cv | rad-dino | q12 | 10 | -0.0013 | [-0.0094, +0.0067] | tied |
| pqkT minus pqk_cv | rad-dino | q64 | 10 | -0.0104 | [-0.0233, +0.0025] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q4 | 10 | -0.0077 | [-0.0201, +0.0047] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q8 | 10 | +0.0007 | [-0.0051, +0.0066] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q12 | 10 | -0.0005 | [-0.0035, +0.0026] | tied |
| pqkU minus rbf_cv | medsiglip-448-v2 | q64 | 10 | -0.0014 | [-0.0031, +0.0002] | tied |
| pqkU minus rbf_cv | rad-dino | q4 | 10 | -0.0064 | [-0.0132, +0.0003] | tied |
| pqkU minus rbf_cv | rad-dino | q8 | 10 | -0.0034 | [-0.0089, +0.0022] | tied |
| pqkU minus rbf_cv | rad-dino | q12 | 10 | -0.0029 | [-0.0088, +0.0030] | tied |
| pqkU minus rbf_cv | rad-dino | q64 | 10 | -0.0006 | [-0.0024, +0.0013] | tied |

| kernel | encoder | cell | seeds | test subjects | mean trained minus untrained | patient-clustered 90% | above 0 |
|---|---|---|---|---|---|---|---|
| fidelity | medsiglip-448-v2 | q4 | 10 | 2308 | -0.0014 | [-0.0078, +0.0049] | no |
| fidelity | rad-dino | q4 | 10 | 2320 | -0.0030 | [-0.0069, +0.0011] | no |
| fidelity | medsiglip-448-v2 | q8 | 10 | 2308 | +0.0002 | [-0.0038, +0.0045] | no |
| fidelity | rad-dino | q8 | 10 | 2320 | -0.0091 | [-0.0146, -0.0034] | no |
| fidelity | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0046 | [-0.0095, +0.0004] | no |
| fidelity | rad-dino | q12 | 10 | 2320 | -0.0046 | [-0.0098, +0.0009] | no |
| fidelity | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0244 | [-0.0351, -0.0145] | no |
| fidelity | rad-dino | q64 | 10 | 2320 | -0.0240 | [-0.0339, -0.0137] | no |
| projected | medsiglip-448-v2 | q4 | 10 | 2308 | +0.0099 | [+0.0022, +0.0176] | yes |
| projected | rad-dino | q4 | 10 | 2320 | +0.0012 | [-0.0037, +0.0061] | no |
| projected | medsiglip-448-v2 | q8 | 10 | 2308 | -0.0071 | [-0.0136, -0.0006] | no |
| projected | rad-dino | q8 | 10 | 2320 | -0.0029 | [-0.0085, +0.0027] | no |
| projected | medsiglip-448-v2 | q12 | 10 | 2308 | -0.0003 | [-0.0056, +0.0050] | no |
| projected | rad-dino | q12 | 10 | 2320 | -0.0052 | [-0.0105, +0.0003] | no |
| projected | medsiglip-448-v2 | q64 | 10 | 2308 | -0.0117 | [-0.0190, -0.0042] | no |
| projected | rad-dino | q64 | 10 | 2320 | -0.0120 | [-0.0192, -0.0051] | no |

| kernel | q | gain | runs | median norm of trained minus initial | scale part | offset part | median largest entry | median start alignment | median alignment gain | median kept iterate | moved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fidelity | 4 | 0.8 | 20 | 3.028 | 1.262 | 2.664 | 1.988 | +0.0505 | +0.0423 | 200 | yes |
| fidelity | 8 | 0.8 | 20 | 4.432 | 2.473 | 3.710 | 2.199 | +0.0490 | +0.0413 | 200 | yes |
| fidelity | 12 | 0.8 | 20 | 6.034 | 3.507 | 4.309 | 2.351 | +0.0565 | +0.0348 | 200 | yes |
| fidelity | 64 | 0.8 | 20 | 15.449 | 8.729 | 12.674 | 3.836 | +0.0501 | +0.0213 | 200 | yes |
| projected | 4 | 0.8 | 20 | 2.946 | 1.535 | 2.278 | 1.837 | +0.0530 | +0.0307 | 200 | yes |
| projected | 8 | 0.8 | 20 | 4.300 | 2.758 | 3.228 | 2.306 | +0.0518 | +0.0361 | 200 | yes |
| projected | 12 | 0.8 | 20 | 5.828 | 3.701 | 4.061 | 2.459 | +0.0537 | +0.0431 | 200 | yes |
| projected | 64 | 0.8 | 20 | 13.711 | 9.646 | 9.904 | 3.251 | +0.0511 | +0.0363 | 200 | yes |
