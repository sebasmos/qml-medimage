# S9b readings (fixed in RUNBOOK_S9b.md)

supported = holds in all 6 (q, N) cells of an encoder, mixed = some, not supported = none.

## R-A1 random rotation: concentration of Shapley share (top 3 qubits) is a PCA-order effect if rotated < 0.80 x unrotated

* quantum: rad-dino not supported; medsiglip not supported  (primary)
* rbf: rad-dino mixed; medsiglip not supported  (A1b, not part of the verdict)
  - rad-dino q=8 N=2000: top-3 share unrotated 0.847, rotated 0.711, ratio 0.84 (no); RBF 0.843 to 0.712; AUC unrotated 0.7151 rotated 0.7149; Spearman PI quantum vs RBF rotated 0.952 (unrotated 0.971); PI vs component order rotated +0.30 (unrotated +0.48); largest component Shapley share 0.471 to 0.353
  - rad-dino q=8 N=8000: top-3 share unrotated 0.804, rotated 0.655, ratio 0.81 (no); RBF 0.794 to 0.649; AUC unrotated 0.7215 rotated 0.7213; Spearman PI quantum vs RBF rotated 0.990 (unrotated 0.986); PI vs component order rotated +0.07 (unrotated +0.61); largest component Shapley share 0.449 to 0.275
  - rad-dino q=12 N=2000: top-3 share unrotated 0.743, rotated 0.604, ratio 0.81 (no); RBF 0.732 to 0.599; AUC unrotated 0.7285 rotated 0.7293; Spearman PI quantum vs RBF rotated 0.972 (unrotated 0.993); PI vs component order rotated +0.24 (unrotated +0.40); largest component Shapley share 0.428 to 0.255
  - rad-dino q=12 N=8000: top-3 share unrotated 0.713, rotated 0.612, ratio 0.86 (no); RBF 0.711 to 0.611; AUC unrotated 0.7340 rotated 0.7341; Spearman PI quantum vs RBF rotated 0.992 (unrotated 0.999); PI vs component order rotated +0.10 (unrotated +0.45); largest component Shapley share 0.410 to 0.277
  - rad-dino q=16 N=2000: top-3 share unrotated 0.755, rotated 0.618, ratio 0.82 (no); RBF 0.698 to 0.600; AUC unrotated 0.7341 rotated 0.7338; Spearman PI quantum vs RBF rotated 0.975 (unrotated 0.978); PI vs component order rotated -0.15 (unrotated +0.39); largest component Shapley share 0.438 to 0.289
  - rad-dino q=16 N=8000: top-3 share unrotated 0.669, rotated 0.541, ratio 0.81 (no); RBF 0.685 to 0.548; AUC unrotated 0.7420 rotated 0.7424; Spearman PI quantum vs RBF rotated 0.988 (unrotated 0.988); PI vs component order rotated +0.11 (unrotated +0.47); largest component Shapley share 0.377 to 0.234
  - medsiglip q=8 N=2000: top-3 share unrotated 0.733, rotated 0.798, ratio 1.09 (no); RBF 0.730 to 0.795; AUC unrotated 0.7305 rotated 0.7299; Spearman PI quantum vs RBF rotated 0.990 (unrotated 1.000); PI vs component order rotated +0.23 (unrotated +0.48); largest component Shapley share 0.377 to 0.364
  - medsiglip q=8 N=8000: top-3 share unrotated 0.726, rotated 0.793, ratio 1.09 (no); RBF 0.724 to 0.788; AUC unrotated 0.7346 rotated 0.7345; Spearman PI quantum vs RBF rotated 0.962 (unrotated 1.000); PI vs component order rotated -0.01 (unrotated +0.55); largest component Shapley share 0.371 to 0.365
  - medsiglip q=12 N=2000: top-3 share unrotated 0.625, rotated 0.661, ratio 1.06 (no); RBF 0.621 to 0.645; AUC unrotated 0.7530 rotated 0.7529; Spearman PI quantum vs RBF rotated 0.973 (unrotated 0.994); PI vs component order rotated +0.02 (unrotated +0.56); largest component Shapley share 0.331 to 0.301
  - medsiglip q=12 N=8000: top-3 share unrotated 0.599, rotated 0.608, ratio 1.02 (no); RBF 0.599 to 0.610; AUC unrotated 0.7586 rotated 0.7581; Spearman PI quantum vs RBF rotated 0.992 (unrotated 0.997); PI vs component order rotated -0.01 (unrotated +0.58); largest component Shapley share 0.317 to 0.309
  - medsiglip q=16 N=2000: top-3 share unrotated 0.615, rotated 0.605, ratio 0.98 (no); RBF 0.623 to 0.611; AUC unrotated 0.7554 rotated 0.7561; Spearman PI quantum vs RBF rotated 0.992 (unrotated 0.994); PI vs component order rotated +0.11 (unrotated +0.65); largest component Shapley share 0.316 to 0.286
  - medsiglip q=16 N=8000: top-3 share unrotated 0.590, rotated 0.556, ratio 0.94 (no); RBF 0.614 to 0.549; AUC unrotated 0.7614 rotated 0.7610; Spearman PI quantum vs RBF rotated 0.982 (unrotated 0.992); PI vs component order rotated +0.12 (unrotated +0.73); largest component Shapley share 0.289 to 0.276

## R-N label-permutation null (20 null fits per cell; observed = draw mean of S8)

* R-N1 (|rho(decision, age)| above null 95th percentile): rad-dino supported; medsiglip supported
* R-N2 (top-PI component |rho_age| above null 95th percentile): rad-dino not supported; medsiglip mixed
* R-N3 (PI agreement quantum vs RBF above null maximum): rad-dino mixed; medsiglip not supported
* R-N4 (max PI above null maximum): rad-dino supported; medsiglip mixed
  - rad-dino q=8 N=2000: null AUC 0.373 to 0.609; |rho dec-age| obs 0.566 vs null median 0.140, q95 0.296, max 0.302 (True); top comp |rho_age| obs 0.365 vs null q95 0.371 (False); PI agreement obs 0.971 vs null median 0.976, max 1.000 (False); max PI obs 0.1217 vs null max 0.0663 (True)
  - rad-dino q=8 N=8000: null AUC 0.385 to 0.594; |rho dec-age| obs 0.593 vs null median 0.087, q95 0.247, max 0.269 (True); top comp |rho_age| obs 0.367 vs null q95 0.390 (False); PI agreement obs 0.986 vs null median 0.976, max 1.000 (False); max PI obs 0.1106 vs null max 0.0949 (True)
  - rad-dino q=12 N=2000: null AUC 0.374 to 0.614; |rho dec-age| obs 0.630 vs null median 0.133, q95 0.294, max 0.297 (True); top comp |rho_age| obs 0.365 vs null q95 0.384 (False); PI agreement obs 0.993 vs null median 0.955, max 0.986 (True); max PI obs 0.1194 vs null max 0.0880 (True)
  - rad-dino q=12 N=8000: null AUC 0.358 to 0.601; |rho dec-age| obs 0.650 vs null median 0.135, q95 0.309, max 0.449 (True); top comp |rho_age| obs 0.367 vs null q95 0.390 (False); PI agreement obs 0.999 vs null median 0.986, max 1.000 (False); max PI obs 0.1124 vs null max 0.0789 (True)
  - rad-dino q=16 N=2000: null AUC 0.386 to 0.597; |rho dec-age| obs 0.655 vs null median 0.138, q95 0.294, max 0.350 (True); top comp |rho_age| obs 0.365 vs null q95 0.381 (False); PI agreement obs 0.978 vs null median 0.949, max 0.994 (False); max PI obs 0.1211 vs null max 0.0901 (True)
  - rad-dino q=16 N=8000: null AUC 0.380 to 0.571; |rho dec-age| obs 0.680 vs null median 0.081, q95 0.294, max 0.317 (True); top comp |rho_age| obs 0.367 vs null q95 0.368 (False); PI agreement obs 0.988 vs null median 0.947, max 0.997 (False); max PI obs 0.1080 vs null max 0.0450 (True)
  - medsiglip q=8 N=2000: null AUC 0.342 to 0.649; |rho dec-age| obs 0.655 vs null median 0.220, q95 0.401, max 0.404 (True); top comp |rho_age| obs 0.408 vs null q95 0.413 (False); PI agreement obs 1.000 vs null median 0.976, max 1.000 (False); max PI obs 0.1068 vs null max 0.1569 (False)
  - medsiglip q=8 N=8000: null AUC 0.356 to 0.650; |rho dec-age| obs 0.673 vs null median 0.157, q95 0.418, max 0.446 (True); top comp |rho_age| obs 0.408 vs null q95 0.411 (False); PI agreement obs 1.000 vs null median 0.976, max 1.000 (False); max PI obs 0.1003 vs null max 0.1237 (False)
  - medsiglip q=12 N=2000: null AUC 0.341 to 0.683; |rho dec-age| obs 0.753 vs null median 0.197, q95 0.441, max 0.534 (True); top comp |rho_age| obs 0.408 vs null q95 0.415 (False); PI agreement obs 0.994 vs null median 0.965, max 1.000 (False); max PI obs 0.1034 vs null max 0.1033 (True)
  - medsiglip q=12 N=8000: null AUC 0.377 to 0.624; |rho dec-age| obs 0.770 vs null median 0.145, q95 0.323, max 0.398 (True); top comp |rho_age| obs 0.408 vs null q95 0.411 (False); PI agreement obs 0.997 vs null median 0.979, max 1.000 (False); max PI obs 0.0921 vs null max 0.1037 (False)
  - medsiglip q=16 N=2000: null AUC 0.370 to 0.633; |rho dec-age| obs 0.751 vs null median 0.085, q95 0.351, max 0.379 (True); top comp |rho_age| obs 0.408 vs null q95 0.406 (True); PI agreement obs 0.994 vs null median 0.988, max 1.000 (False); max PI obs 0.1036 vs null max 0.1052 (False)
  - medsiglip q=16 N=8000: null AUC 0.349 to 0.646; |rho dec-age| obs 0.767 vs null median 0.098, q95 0.454, max 0.482 (True); top comp |rho_age| obs 0.408 vs null q95 0.406 (True); PI agreement obs 0.992 vs null median 0.953, max 1.000 (False); max PI obs 0.0953 vs null max 0.1099 (False)

## R-X1 precision: complex64 adequate if every task has |AUC diff| <= 5e-4 and sign flips <= 0.5 percent

* all 8 tasks ok: False
  - medsiglip q=12 N=2000: AUC c128 0.75079 c64 0.75080 diff -9.35e-06; sign flips 0.0002; max |dec diff| 1.33e-03 (sd 0.97); disagreement set c64 134 c128 133 overlap 133; c128 vs S5 AUC 0.0e+00; ok
  - medsiglip q=12 N=8000: AUC c128 0.75825 c64 0.75824 diff +1.04e-05; sign flips 0.0000; max |dec diff| 2.40e-03 (sd 1.01); disagreement set c64 75 c128 75 overlap 75; c128 vs S5 AUC 0.0e+00; ok
  - medsiglip q=16 N=2000: AUC c128 0.75079 c64 0.75080 diff -1.17e-05; sign flips 0.0000; max |dec diff| 7.94e-04 (sd 0.97); disagreement set c64 123 c128 123 overlap 123; c128 vs S5 AUC 1.1e-16; ok
  - medsiglip q=16 N=8000: AUC c128 0.76003 c64 0.76003 diff +3.84e-07; sign flips 0.0002; max |dec diff| 2.90e-03 (sd 1.02); disagreement set c64 209 c128 208 overlap 208; c128 vs S5 AUC 1.1e-16; ok
  - rad-dino q=12 N=2000: AUC c128 0.72385 c64 0.72384 diff +1.02e-06; sign flips 0.0002; max |dec diff| 1.95e-03 (sd 0.87); disagreement set c64 53 c128 52 overlap 52; c128 vs S5 AUC 0.0e+00; ok
  - rad-dino q=12 N=8000: AUC c128 0.72881 c64 0.72880 diff +1.28e-05; sign flips 0.0005; max |dec diff| 1.46e-02 (sd 0.92); disagreement set c64 44 c128 41 overlap 41; c128 vs S5 AUC 0.0e+00; ok
  - rad-dino q=16 N=2000: AUC c128 0.72606 c64 0.72606 diff -2.05e-06; sign flips 0.0000; max |dec diff| 1.18e-03 (sd 0.90); disagreement set c64 126 c128 126 overlap 126; c128 vs S5 AUC 0.0e+00; ok
  - rad-dino q=16 N=8000: AUC c128 0.73836 c64 0.73825 diff +1.18e-04; sign flips 0.0087; max |dec diff| 1.23e-01 (sd 0.94); disagreement set c64 83 c128 73 overlap 52; c128 vs S5 AUC 2.3e-06; NOT ok

## (b) partial correlations and regression

* R-B1 (top component age link survives control of AP and portable: |partial| >= 0.3): rad-dino supported; medsiglip supported
* R-B2 (decision function age link survives control: |partial| >= 0.3): rad-dino supported; medsiglip supported
* R-B3 (top component carried by view: |partial(AP | age)| >= 0.3): rad-dino supported; medsiglip supported
* R-B4 (age has the largest partial R2 and >= 0.10): rad-dino supported; medsiglip supported
* 'The model mostly reads age' (R-B1 and R-B2 and R-B4 all supported): rad-dino supported; medsiglip supported
  - rad-dino q=8 N=2000: top comp |zero-order age| +0.365 [+0.348, +0.383], partial age|AP,portable +0.307 [+0.288, +0.326], partial AP|age +0.792 [+0.785, +0.799]; decision zero-order age -0.566 [-0.579, -0.554], partial age|AP,portable -0.529 [-0.542, -0.514], partial AP|age -0.467 [-0.483, -0.451]; regression R2 0.462, partial R2: age 0.244, sex 0.014, race 0.004, view 0.141, portable 0.006; B1 True B2 True B3 True B4 True
  - rad-dino q=8 N=8000: top comp |zero-order age| +0.367 [+0.350, +0.385], partial age|AP,portable +0.310 [+0.292, +0.330], partial AP|age +0.800 [+0.793, +0.807]; decision zero-order age -0.593 [-0.605, -0.580], partial age|AP,portable -0.556 [-0.570, -0.542], partial AP|age -0.422 [-0.439, -0.404]; regression R2 0.465, partial R2: age 0.275, sex 0.025, race 0.003, view 0.123, portable 0.010; B1 True B2 True B3 True B4 True
  - rad-dino q=12 N=2000: top comp |zero-order age| +0.365 [+0.348, +0.383], partial age|AP,portable +0.307 [+0.288, +0.326], partial AP|age +0.792 [+0.785, +0.799]; decision zero-order age -0.630 [-0.641, -0.619], partial age|AP,portable -0.601 [-0.613, -0.589], partial AP|age -0.426 [-0.442, -0.411]; regression R2 0.500, partial R2: age 0.324, sex 0.019, race 0.004, view 0.125, portable 0.008; B1 True B2 True B3 True B4 True
  - rad-dino q=12 N=8000: top comp |zero-order age| +0.367 [+0.350, +0.385], partial age|AP,portable +0.310 [+0.292, +0.330], partial AP|age +0.800 [+0.793, +0.807]; decision zero-order age -0.650 [-0.661, -0.638], partial age|AP,portable -0.621 [-0.633, -0.608], partial AP|age -0.397 [-0.415, -0.378]; regression R2 0.505, partial R2: age 0.347, sex 0.030, race 0.002, view 0.111, portable 0.008; B1 True B2 True B3 True B4 True
  - rad-dino q=16 N=2000: top comp |zero-order age| +0.365 [+0.348, +0.383], partial age|AP,portable +0.307 [+0.288, +0.326], partial AP|age +0.792 [+0.785, +0.799]; decision zero-order age -0.655 [-0.666, -0.644], partial age|AP,portable -0.629 [-0.641, -0.617], partial AP|age -0.401 [-0.418, -0.385]; regression R2 0.505, partial R2: age 0.351, sex 0.012, race 0.004, view 0.116, portable 0.009; B1 True B2 True B3 True B4 True
  - rad-dino q=16 N=8000: top comp |zero-order age| +0.367 [+0.350, +0.385], partial age|AP,portable +0.310 [+0.292, +0.330], partial AP|age +0.800 [+0.793, +0.807]; decision zero-order age -0.680 [-0.691, -0.669], partial age|AP,portable -0.655 [-0.666, -0.643], partial AP|age -0.372 [-0.390, -0.354]; regression R2 0.524, partial R2: age 0.391, sex 0.022, race 0.004, view 0.097, portable 0.006; B1 True B2 True B3 True B4 True
  - medsiglip q=8 N=2000: top comp |zero-order age| +0.408 [+0.390, +0.426], partial age|AP,portable +0.385 [+0.366, +0.404], partial AP|age +0.606 [+0.591, +0.618]; decision zero-order age -0.655 [-0.666, -0.643], partial age|AP,portable -0.639 [-0.652, -0.626], partial AP|age -0.471 [-0.485, -0.455]; regression R2 0.573, partial R2: age 0.395, sex 0.033, race 0.007, view 0.095, portable 0.004; B1 True B2 True B3 True B4 True
  - medsiglip q=8 N=8000: top comp |zero-order age| +0.408 [+0.391, +0.426], partial age|AP,portable +0.385 [+0.366, +0.404], partial AP|age +0.603 [+0.588, +0.616]; decision zero-order age -0.673 [-0.684, -0.661], partial age|AP,portable -0.656 [-0.669, -0.643], partial AP|age -0.464 [-0.480, -0.447]; regression R2 0.590, partial R2: age 0.416, sex 0.054, race 0.007, view 0.101, portable 0.001; B1 True B2 True B3 True B4 True
  - medsiglip q=12 N=2000: top comp |zero-order age| +0.408 [+0.390, +0.426], partial age|AP,portable +0.385 [+0.366, +0.404], partial AP|age +0.606 [+0.591, +0.618]; decision zero-order age -0.753 [-0.762, -0.744], partial age|AP,portable -0.741 [-0.750, -0.731], partial AP|age -0.379 [-0.395, -0.361]; regression R2 0.627, partial R2: age 0.527, sex 0.011, race 0.005, view 0.067, portable 0.002; B1 True B2 True B3 True B4 True
  - medsiglip q=12 N=8000: top comp |zero-order age| +0.408 [+0.391, +0.426], partial age|AP,portable +0.385 [+0.366, +0.404], partial AP|age +0.603 [+0.588, +0.616]; decision zero-order age -0.770 [-0.779, -0.762], partial age|AP,portable -0.755 [-0.765, -0.746], partial AP|age -0.344 [-0.361, -0.325]; regression R2 0.619, partial R2: age 0.525, sex 0.026, race 0.004, view 0.069, portable 0.003; B1 True B2 True B3 True B4 True
  - medsiglip q=16 N=2000: top comp |zero-order age| +0.408 [+0.390, +0.426], partial age|AP,portable +0.385 [+0.366, +0.404], partial AP|age +0.606 [+0.591, +0.618]; decision zero-order age -0.751 [-0.761, -0.742], partial age|AP,portable -0.736 [-0.745, -0.726], partial AP|age -0.361 [-0.377, -0.344]; regression R2 0.624, partial R2: age 0.525, sex 0.014, race 0.005, view 0.080, portable 0.003; B1 True B2 True B3 True B4 True
  - medsiglip q=16 N=8000: top comp |zero-order age| +0.408 [+0.391, +0.426], partial age|AP,portable +0.385 [+0.366, +0.404], partial AP|age +0.603 [+0.588, +0.616]; decision zero-order age -0.767 [-0.776, -0.759], partial age|AP,portable -0.752 [-0.761, -0.742], partial AP|age -0.339 [-0.357, -0.320]; regression R2 0.623, partial R2: age 0.529, sex 0.023, race 0.003, view 0.083, portable 0.008; B1 True B2 True B3 True B4 True

## (c) age-only against full-embedding fairness, N = 36,837, same 6,000 test rows

* rad-dino: R-C1 (S7 quantum beats age only) supported: 0.7854 - 0.7739 = +0.0115 [+0.0025, +0.0200]; R-C2 (beats age + sex + view) not supported: 0.7898, gap -0.0044 [-0.0123, +0.0032]
* medsiglip: R-C1 (S7 quantum beats age only) not supported: 0.7810 - 0.7739 = +0.0071 [-0.0022, +0.0159]; R-C2 (beats age + sex + view) not supported: 0.7898, gap -0.0088 [-0.0170, -0.0006]

| encoder | model | AUC | source |
|---|---|---|---|
| rad-dino | quantum_S7 | 0.7854 | S7 scores |
| rad-dino | rbf_S7 | 0.7855 | S7 scores |
| rad-dino | logreg_S7 | 0.7837 | S7 scores |
| rad-dino | age_only | 0.7739 | metadata only, fit here |
| rad-dino | age_sex_view | 0.7898 | metadata only, fit here |
| rad-dino | meta_all | 0.8027 | metadata only, fit here |
| rad-dino | quantum_S8_q16_N8000 | 0.7420 | S8 draw mean, context only (q = 16) |
| rad-dino | age_only_S8_N8000 | 0.7743 | S8 draw mean, context only (q = 16) |
| rad-dino | meta_all_S8_N8000 | 0.8016 | S8 draw mean, context only (q = 16) |
| medsiglip | quantum_S7 | 0.7810 | S7 scores |
| medsiglip | rbf_S7 | 0.7810 | S7 scores |
| medsiglip | logreg_S7 | 0.7768 | S7 scores |
| medsiglip | age_only | 0.7739 | metadata only, fit here |
| medsiglip | age_sex_view | 0.7898 | metadata only, fit here |
| medsiglip | meta_all | 0.8027 | metadata only, fit here |
| medsiglip | quantum_S8_q16_N8000 | 0.7614 | S8 draw mean, context only (q = 16) |
| medsiglip | age_only_S8_N8000 | 0.7743 | S8 draw mean, context only (q = 16) |
| medsiglip | meta_all_S8_N8000 | 0.8016 | S8 draw mean, context only (q = 16) |

| encoder | a minus b | AUC a | AUC b | gap | 90% interval |
|---|---|---|---|---|---|
| rad-dino | quantum_S7 - age_only | 0.7854 | 0.7739 | +0.0115 | [+0.0025, +0.0200] |
| rad-dino | quantum_S7 - age_sex_view | 0.7854 | 0.7898 | -0.0044 | [-0.0123, +0.0032] |
| rad-dino | quantum_S7 - meta_all | 0.7854 | 0.8027 | -0.0172 | [-0.0255, -0.0095] |
| rad-dino | quantum_S7 - rbf_S7 | 0.7854 | 0.7855 | -0.0000 | [-0.0001, +0.0000] |
| rad-dino | quantum_S7 - logreg_S7 | 0.7854 | 0.7837 | +0.0017 | [-0.0005, +0.0041] |
| rad-dino | rbf_S7 - age_only | 0.7855 | 0.7739 | +0.0116 | [+0.0025, +0.0200] |
| rad-dino | logreg_S7 - age_only | 0.7837 | 0.7739 | +0.0098 | [+0.0004, +0.0185] |
| medsiglip | quantum_S7 - age_only | 0.7810 | 0.7739 | +0.0071 | [-0.0022, +0.0159] |
| medsiglip | quantum_S7 - age_sex_view | 0.7810 | 0.7898 | -0.0088 | [-0.0170, -0.0006] |
| medsiglip | quantum_S7 - meta_all | 0.7810 | 0.8027 | -0.0217 | [-0.0306, -0.0141] |
| medsiglip | quantum_S7 - rbf_S7 | 0.7810 | 0.7810 | -0.0000 | [-0.0001, -0.0000] |
| medsiglip | quantum_S7 - logreg_S7 | 0.7810 | 0.7768 | +0.0042 | [+0.0021, +0.0064] |
| medsiglip | rbf_S7 - age_only | 0.7810 | 0.7739 | +0.0071 | [-0.0022, +0.0160] |
| medsiglip | logreg_S7 - age_only | 0.7768 | 0.7739 | +0.0029 | [-0.0067, +0.0116] |

## (d) R-D1 stricter disagreement test (pooled over 5 draws)

* rad-dino not supported; medsiglip mixed
  - rad-dino q=8 N=2000: pooled size 723 (637 patients); age SMD -0.146 [-0.208, -0.084]; KS 0.089 [0.074, 0.121] vs null q95 0.050; mean age set 60.1 vs complement 62.6; SMD sex -0.113, AP +0.044, portable +0.111; does not meet
  - rad-dino q=8 N=8000: pooled size 630 (532 patients); age SMD -0.078 [-0.151, -0.001]; KS 0.075 [0.063, 0.111] vs null q95 0.059; mean age set 61.3 vs complement 62.6; SMD sex -0.109, AP +0.210, portable +0.256; does not meet
  - rad-dino q=12 N=2000: pooled size 855 (758 patients); age SMD -0.067 [-0.122, -0.007]; KS 0.084 [0.073, 0.114] vs null q95 0.048; mean age set 61.5 vs complement 62.6; SMD sex -0.081, AP +0.021, portable +0.028; does not meet
  - rad-dino q=12 N=8000: pooled size 417 (376 patients); age SMD -0.078 [-0.157, -0.001]; KS 0.106 [0.080, 0.147] vs null q95 0.069; mean age set 61.3 vs complement 62.6; SMD sex -0.059, AP +0.137, portable +0.245; does not meet
  - rad-dino q=16 N=2000: pooled size 599 (545 patients); age SMD -0.117 [-0.183, -0.049]; KS 0.123 [0.103, 0.149] vs null q95 0.054; mean age set 60.6 vs complement 62.6; SMD sex -0.214, AP +0.067, portable +0.124; does not meet
  - rad-dino q=16 N=8000: pooled size 627 (548 patients); age SMD -0.033 [-0.094, +0.027]; KS 0.129 [0.110, 0.159] vs null q95 0.056; mean age set 62.0 vs complement 62.6; SMD sex -0.046, AP +0.004, portable +0.106; does not meet
  - medsiglip q=8 N=2000: pooled size 568 (510 patients); age SMD -0.232 [-0.304, -0.160]; KS 0.132 [0.107, 0.164] vs null q95 0.059; mean age set 58.6 vs complement 62.6; SMD sex -0.257, AP +0.026, portable +0.140; MEETS
  - medsiglip q=8 N=8000: pooled size 507 (403 patients); age SMD -0.000 [-0.079, +0.082]; KS 0.088 [0.082, 0.130] vs null q95 0.066; mean age set 62.6 vs complement 62.6; SMD sex -0.144, AP +0.094, portable +0.157; does not meet
  - medsiglip q=12 N=2000: pooled size 782 (666 patients); age SMD -0.138 [-0.196, -0.079]; KS 0.158 [0.139, 0.184] vs null q95 0.049; mean age set 60.4 vs complement 62.6; SMD sex -0.257, AP +0.070, portable +0.134; does not meet
  - medsiglip q=12 N=8000: pooled size 378 (325 patients); age SMD -0.038 [-0.114, +0.042]; KS 0.121 [0.101, 0.160] vs null q95 0.076; mean age set 62.0 vs complement 62.6; SMD sex -0.127, AP +0.217, portable +0.302; does not meet
  - medsiglip q=16 N=2000: pooled size 441 (401 patients); age SMD -0.156 [-0.226, -0.086]; KS 0.168 [0.145, 0.197] vs null q95 0.064; mean age set 60.1 vs complement 62.6; SMD sex -0.091, AP +0.069, portable +0.129; does not meet
  - medsiglip q=16 N=8000: pooled size 677 (534 patients); age SMD -0.098 [-0.162, -0.030]; KS 0.152 [0.131, 0.186] vs null q95 0.059; mean age set 61.1 vs complement 62.6; SMD sex -0.080, AP +0.115, portable +0.199; does not meet
