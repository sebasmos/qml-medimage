# N3 summary: composite CheXpert labels

1350 rows in all_results.csv; testable labels (3): C2, C3, C6. Not testable (mean test positives < 40): C1, C4, C5. Seeds 0-9. Positive class = finding. F1 = test F1 of the positive class, mean over seeds. p = Holm-adjusted one-sided exact sign-flip / bootstrap p of QSVM(beta=1) > baseline (family = testable labels).

## Labels: prevalence and rows (mean over 3 encoders x 10 seeds)

| label | rows kept | uncertain dropped | prevalence | train pos | test pos | testable |
|---|---|---|---|---|---|---|
| C1 | 2259 | 111 | 0.054 | 97 | 12.2 | no |
| C2 | 2185 | 186 | 0.203 | 355 | 44.5 | yes |
| C3 | 2198 | 173 | 0.190 | 334 | 42.0 | yes |
| C4 | 2026 | 345 | 0.195 | 317 | 39.7 | no |
| C5 | 2304 | 67 | 0.056 | 103 | 13.0 | no |
| C6 | 2287 | 84 | 0.286 | 523 | 65.7 | yes |

## Mean F1 and paired p, per label, encoder, q

| label | encoder | q | QSVM b1 | QSVM b0.25 | linear | RBF | CV-RBF | p_sf vs lin | p_sf vs RBF | p_boot vs lin | p_boot vs RBF | wins vs lin/RBF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2 | medsiglip-448-v2 | 4 | 0.642 | 0.637 | 0.640 | 0.642 | 0.629 | 0.348 | 0.875 | 0.356 | 0.927 | 5/5 |
| C2 | medsiglip-448-v2 | 8 | 0.676 | 0.673 | 0.672 | 0.674 | 0.681 | 0.469 | 0.940 | 0.428 | 0.961 | 5/6 |
| C2 | medsiglip-448-v2 | 16 | 0.664 | 0.673 | 0.673 | 0.673 | 0.684 | 1.000 | 1.000 | 1.000 | 1.000 | 3/3 |
| C2 | rad-dino | 4 | 0.499 | 0.493 | 0.493 | 0.509 | 0.503 | 0.621 | 1.000 | 0.509 | 1.000 | 5/3 |
| C2 | rad-dino | 8 | 0.525 | 0.504 | 0.516 | 0.538 | 0.539 | 0.422 | 0.969 | 0.354 | 0.993 | 6/2 |
| C2 | rad-dino | 16 | 0.558 | 0.543 | 0.534 | 0.552 | 0.553 | 0.091 | 0.401 | 0.028 | 0.310 | 6/6 |
| C2 | xraysiglip | 4 | 0.658 | 0.657 | 0.663 | 0.659 | 0.659 | 0.932 | 1.000 | 0.980 | 1.000 | 3/6 |
| C2 | xraysiglip | 8 | 0.689 | 0.687 | 0.689 | 0.685 | 0.686 | 0.996 | 0.732 | 0.995 | 0.653 | 4/4 |
| C2 | xraysiglip | 16 | 0.703 | 0.707 | 0.701 | 0.703 | 0.699 | 1.000 | 1.000 | 1.000 | 1.000 | 6/4 |
| C3 | medsiglip-448-v2 | 4 | 0.466 | 0.464 | 0.456 | 0.472 | 0.465 | 0.172 | 0.875 | 0.116 | 0.927 | 6/2 |
| C3 | medsiglip-448-v2 | 8 | 0.481 | 0.473 | 0.469 | 0.483 | 0.480 | 0.161 | 0.940 | 0.084 | 0.961 | 7/4 |
| C3 | medsiglip-448-v2 | 16 | 0.474 | 0.483 | 0.481 | 0.486 | 0.484 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 |
| C3 | rad-dino | 4 | 0.430 | 0.431 | 0.433 | 0.442 | 0.429 | 1.000 | 1.000 | 1.000 | 1.000 | 4/2 |
| C3 | rad-dino | 8 | 0.435 | 0.433 | 0.437 | 0.434 | 0.436 | 1.000 | 0.850 | 1.000 | 0.830 | 4/6 |
| C3 | rad-dino | 16 | 0.463 | 0.459 | 0.467 | 0.465 | 0.465 | 1.000 | 0.613 | 1.000 | 0.618 | 5/4 |
| C3 | xraysiglip | 4 | 0.467 | 0.466 | 0.467 | 0.470 | 0.472 | 0.932 | 1.000 | 0.980 | 1.000 | 6/4 |
| C3 | xraysiglip | 8 | 0.491 | 0.496 | 0.498 | 0.491 | 0.495 | 0.996 | 0.732 | 0.995 | 0.653 | 4/5 |
| C3 | xraysiglip | 16 | 0.493 | 0.504 | 0.499 | 0.503 | 0.499 | 1.000 | 1.000 | 1.000 | 1.000 | 4/2 |
| C6 | medsiglip-448-v2 | 4 | 0.571 | 0.564 | 0.557 | 0.566 | 0.566 | 0.021 | 0.243 | 0.000 | 0.184 | 8/8 |
| C6 | medsiglip-448-v2 | 8 | 0.568 | 0.571 | 0.562 | 0.566 | 0.575 | 0.469 | 0.940 | 0.428 | 0.961 | 5/6 |
| C6 | medsiglip-448-v2 | 16 | 0.565 | 0.571 | 0.571 | 0.560 | 0.570 | 1.000 | 0.431 | 1.000 | 0.372 | 6/8 |
| C6 | rad-dino | 4 | 0.510 | 0.517 | 0.524 | 0.512 | 0.512 | 1.000 | 1.000 | 1.000 | 1.000 | 1/3 |
| C6 | rad-dino | 8 | 0.520 | 0.522 | 0.525 | 0.516 | 0.523 | 1.000 | 0.633 | 1.000 | 0.532 | 5/5 |
| C6 | rad-dino | 16 | 0.519 | 0.526 | 0.533 | 0.515 | 0.527 | 1.000 | 0.401 | 1.000 | 0.310 | 4/5 |
| C6 | xraysiglip | 4 | 0.585 | 0.582 | 0.575 | 0.577 | 0.581 | 0.064 | 0.094 | 0.009 | 0.018 | 7/5 |
| C6 | xraysiglip | 8 | 0.593 | 0.586 | 0.583 | 0.591 | 0.592 | 0.448 | 0.732 | 0.363 | 0.653 | 6/4 |
| C6 | xraysiglip | 16 | 0.571 | 0.596 | 0.589 | 0.580 | 0.592 | 1.000 | 1.000 | 1.000 | 1.000 | 2/2 |

## Pre-registered rule: quantum-favourable labels

QSVM beta=1 significant (both Holm-adjusted p < 0.05) against BOTH linear and RBF in >= 2 of 3 encoders at the same q: **0** (label, q) combinations.

| q | label | encoders significant | encoders with 5/5 wins vs both | favourable |
|---|---|---|---|---|

Secondary, beta=0.25: favourable combinations **0**.

## Raw (uncorrected) one-sided p < 0.05 cells, real labels; expected by chance = 0.05 x cells

| qsvm | baseline | cells | raw sign-flip p<0.05 | raw bootstrap p<0.05 | expected |
|---|---|---|---|---|---|
| qsvm_bal | svm_linear_bal | 27 | 3 | 4 | 1.4 |
| qsvm_bal | svm_rbf_bal | 27 | 1 | 1 | 1.4 |
| qsvm_bal | svm_rbf_cv | 27 | 1 | 1 | 1.4 |
| qsvm_bal_b0.25 | svm_linear_bal | 27 | 3 | 5 | 1.4 |
| qsvm_bal_b0.25 | svm_rbf_bal | 27 | 2 | 2 | 1.4 |
| qsvm_bal_b0.25 | svm_rbf_cv | 27 | 0 | 1 | 1.4 |

## Significant / all-seeds-win cells by comparison

| qsvm | baseline | cells | Holm-significant | 5/5 wins (uncorrected, p=1/32) | mean delta F1 |
|---|---|---|---|---|---|
| qsvm_bal | svm_linear_bal | 27 | 1 | 0 | +0.0003 |
| qsvm_bal | svm_rbf_bal | 27 | 0 | 0 | -0.0018 |
| qsvm_bal | svm_rbf_cv | 27 | 1 | 0 | -0.0030 |
| qsvm_bal_b0.25 | svm_linear_bal | 27 | 0 | 0 | +0.0004 |
| qsvm_bal_b0.25 | svm_rbf_bal | 27 | 0 | 0 | -0.0016 |
| qsvm_bal_b0.25 | svm_rbf_cv | 27 | 0 | 0 | -0.0028 |

## Geometry per label (mean over seeds)

| label | encoder | q | g(RBF to Q) | s_Q | s_RBF | s_Q/s_RBF | KTA_Q | KTA_RBF | r = s_RBF/(g^2 s_Q) |
|---|---|---|---|---|---|---|---|---|---|
| C2 | medsiglip-448-v2 | 4 | 1.34 | 2.4 | 3.6 | 0.68 | 0.2435 | 0.1929 | 0.823 |
| C2 | medsiglip-448-v2 | 8 | 1.17 | 4.2 | 5.0 | 0.83 | 0.2111 | 0.1747 | 0.883 |
| C2 | medsiglip-448-v2 | 16 | 0.97 | 7.6 | 6.6 | 1.15 | 0.1627 | 0.1523 | 0.919 |
| C2 | rad-dino | 4 | 1.41 | 2.5 | 3.6 | 0.68 | 0.0928 | 0.0946 | 0.738 |
| C2 | rad-dino | 8 | 1.21 | 4.1 | 5.0 | 0.82 | 0.0918 | 0.0855 | 0.825 |
| C2 | rad-dino | 16 | 1.10 | 7.0 | 5.9 | 1.19 | 0.0932 | 0.0763 | 0.697 |
| C2 | xraysiglip | 4 | 1.32 | 2.8 | 4.0 | 0.69 | 0.2482 | 0.1994 | 0.840 |
| C2 | xraysiglip | 8 | 1.18 | 4.8 | 5.7 | 0.84 | 0.2268 | 0.1931 | 0.851 |
| C2 | xraysiglip | 16 | 1.04 | 7.7 | 7.0 | 1.10 | 0.1804 | 0.1760 | 0.843 |
| C3 | medsiglip-448-v2 | 4 | 1.35 | 1.5 | 2.5 | 0.63 | 0.0979 | 0.0798 | 0.873 |
| C3 | medsiglip-448-v2 | 8 | 1.17 | 2.8 | 3.4 | 0.83 | 0.0877 | 0.0732 | 0.882 |
| C3 | medsiglip-448-v2 | 16 | 0.97 | 5.7 | 4.3 | 1.34 | 0.0723 | 0.0642 | 0.793 |
| C3 | rad-dino | 4 | 1.36 | 1.6 | 2.5 | 0.64 | 0.0425 | 0.0402 | 0.831 |
| C3 | rad-dino | 8 | 1.18 | 2.8 | 3.2 | 0.85 | 0.0410 | 0.0361 | 0.834 |
| C3 | rad-dino | 16 | 1.09 | 5.3 | 4.1 | 1.30 | 0.0412 | 0.0343 | 0.652 |
| C3 | xraysiglip | 4 | 1.32 | 1.7 | 2.7 | 0.63 | 0.0978 | 0.0766 | 0.912 |
| C3 | xraysiglip | 8 | 1.18 | 3.3 | 3.8 | 0.85 | 0.0951 | 0.0810 | 0.851 |
| C3 | xraysiglip | 16 | 1.04 | 5.5 | 4.5 | 1.24 | 0.0816 | 0.0767 | 0.748 |
| C6 | medsiglip-448-v2 | 4 | 1.34 | 1.4 | 2.0 | 0.71 | 0.1064 | 0.0902 | 0.776 |
| C6 | medsiglip-448-v2 | 8 | 1.17 | 2.5 | 2.9 | 0.85 | 0.0940 | 0.0799 | 0.866 |
| C6 | medsiglip-448-v2 | 16 | 0.97 | 5.1 | 4.2 | 1.21 | 0.0807 | 0.0711 | 0.869 |
| C6 | rad-dino | 4 | 1.42 | 1.4 | 2.2 | 0.65 | 0.0548 | 0.0493 | 0.762 |
| C6 | rad-dino | 8 | 1.18 | 2.3 | 2.8 | 0.83 | 0.0512 | 0.0435 | 0.855 |
| C6 | rad-dino | 16 | 1.10 | 4.4 | 3.6 | 1.22 | 0.0483 | 0.0391 | 0.675 |
| C6 | xraysiglip | 4 | 1.32 | 1.6 | 2.2 | 0.70 | 0.1088 | 0.0873 | 0.820 |
| C6 | xraysiglip | 8 | 1.19 | 2.7 | 3.2 | 0.84 | 0.1018 | 0.0873 | 0.840 |
| C6 | xraysiglip | 16 | 1.04 | 4.6 | 4.1 | 1.14 | 0.0926 | 0.0852 | 0.811 |

Top-3 labels by mean r at q = 8 (over encoders and seeds): C3, C6, C2.

| label | mean r (q=8) |
|---|---|
| C3 | 0.856 |
| C6 | 0.854 |
| C2 | 0.853 |

## Interaction order: QSVM(b1) minus RBF F1 gap, composite vs mean of its single-finding components (G2)

Components not available in G2 (not testable there) and omitted: Edema. Splits differ, so descriptive only. diff = composite gap minus components gap (positive = gap larger for the composite).

| label | order | q | gap composite (vs RBF) | gap components | diff vs RBF | diff vs linear |
|---|---|---|---|---|---|---|
| C2 | 2 | 4 | -0.0036 | -0.0040 | +0.0003 | +0.0059 |
| C2 | 2 | 8 | -0.0026 | -0.0021 | -0.0005 | -0.0012 |
| C2 | 2 | 16 | -0.0009 | +0.0002 | -0.0012 | +0.0012 |
| C3 | 2 | 4 | -0.0067 | -0.0038 | -0.0028 | +0.0035 |
| C3 | 2 | 8 | -0.0005 | -0.0002 | -0.0003 | -0.0053 |
| C3 | 2 | 16 | -0.0077 | -0.0033 | -0.0044 | -0.0082 |
| C6 | 2 | 4 | +0.0034 | -0.0018 | +0.0051 | +0.0033 |
| C6 | 2 | 8 | +0.0027 | +0.0007 | +0.0020 | +0.0121 |
| C6 | 2 | 16 | +0.0001 | -0.0054 | +0.0055 | +0.0038 |

| order | cells | gap composite vs RBF | gap composite vs linear | diff vs RBF | diff vs linear |
|---|---|---|---|---|---|
| 2 | 27 | -0.0018 | +0.0003 | +0.0004 | +0.0017 |

## Permuted-label null (qsvm_bal, linear, RBF)

Raw one-sided p < 0.05 on permuted labels (sign-flip / bootstrap / two-sided sign-flip) per baseline: svm_linear_bal: 1/1/5 of 27; svm_rbf_bal: 0/0/1 of 27

Rows: 810. Favourable (label, q) combinations on permuted labels: 0. Holm-significant comparisons: 0 of 54.
Cells (label, encoder, q) with 5/5 wins over BOTH baselines: real labels 0 / 27; permuted labels 0 / 27.
Mean delta F1 QSVM minus linear / RBF, real: +0.0003 / -0.0018; permuted: -0.0130 / -0.0035.

