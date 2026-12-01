# G2 summary: CheXpert finding labels

2700 rows in all_results.csv; testable labels (6): Atelectasis, Cardiomegaly, Lung Opacity, No Finding, Pleural Effusion, Support Devices. Not testable (mean test positives < 30): Consolidation, Edema, Enlarged Cardiomediastinum, Fracture, Lung Lesion, Pleural Other, Pneumonia, Pneumothorax. Seeds 0-9 (Amendment 1). Positive class = finding. F1 = test F1 of the positive class, mean over seeds. p = Holm-adjusted one-sided exact sign-flip / bootstrap p of QSVM(beta=1) > baseline (family = testable labels).

## Labels: prevalence and rows (mean over 3 encoders x 5 seeds)

| label | rows kept | uncertain dropped | prevalence | train pos | test pos | testable |
|---|---|---|---|---|---|---|
| Atelectasis | 2250 | 120 | 0.172 | 310 | 38.8 | yes |
| Cardiomegaly | 2321 | 49 | 0.170 | 316 | 39.8 | yes |
| Consolidation | 2329 | 41 | 0.034 | 64 | 8.0 | no |
| Edema | 2243 | 128 | 0.095 | 171 | 21.2 | no |
| Enlarged Cardiomediastinum | 2302 | 69 | 0.025 | 46 | 5.8 | no |
| Fracture | 2362 | 8 | 0.019 | 35 | 4.4 | no |
| Lung Lesion | 2356 | 14 | 0.025 | 48 | 6.4 | no |
| Lung Opacity | 2333 | 38 | 0.200 | 374 | 46.6 | yes |
| No Finding | 2370 | 0 | 0.415 | 787 | 98.6 | yes |
| Pleural Effusion | 2308 | 63 | 0.161 | 297 | 36.9 | yes |
| Pleural Other | 2362 | 9 | 0.007 | 13 | 2.0 | no |
| Pneumonia | 2170 | 200 | 0.064 | 111 | 14.0 | no |
| Pneumothorax | 2361 | 9 | 0.025 | 48 | 6.2 | no |
| Support Devices | 2368 | 3 | 0.190 | 361 | 44.8 | yes |

## Mean F1 and paired p, per label, encoder, q

| label | encoder | q | QSVM b1 | QSVM b0.25 | linear | RBF | CV-RBF | p_sf vs lin | p_sf vs RBF | p_boot vs lin | p_boot vs RBF | wins vs lin/RBF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Atelectasis | medsiglip-448-v2 | 4 | 0.426 | 0.428 | 0.432 | 0.436 | 0.427 | 1.000 | 1.000 | 1.000 | 1.000 | 4/2 |
| Atelectasis | medsiglip-448-v2 | 8 | 0.470 | 0.454 | 0.457 | 0.465 | 0.472 | 0.469 | 0.867 | 0.310 | 0.568 | 8/6 |
| Atelectasis | medsiglip-448-v2 | 16 | 0.470 | 0.473 | 0.466 | 0.480 | 0.477 | 1.000 | 1.000 | 1.000 | 1.000 | 5/4 |
| Atelectasis | rad-dino | 4 | 0.367 | 0.361 | 0.358 | 0.363 | 0.360 | 0.586 | 1.000 | 0.485 | 1.000 | 8/6 |
| Atelectasis | rad-dino | 8 | 0.399 | 0.391 | 0.386 | 0.394 | 0.387 | 0.396 | 0.949 | 0.248 | 0.739 | 6/5 |
| Atelectasis | rad-dino | 16 | 0.418 | 0.411 | 0.413 | 0.418 | 0.414 | 0.973 | 1.000 | 0.918 | 1.000 | 7/5 |
| Atelectasis | xraysiglip | 4 | 0.419 | 0.415 | 0.413 | 0.425 | 0.425 | 0.254 | 1.000 | 0.138 | 1.000 | 7/5 |
| Atelectasis | xraysiglip | 8 | 0.473 | 0.480 | 0.479 | 0.479 | 0.484 | 1.000 | 1.000 | 1.000 | 1.000 | 5/5 |
| Atelectasis | xraysiglip | 16 | 0.486 | 0.498 | 0.492 | 0.497 | 0.498 | 1.000 | 1.000 | 1.000 | 1.000 | 4/1 |
| Cardiomegaly | medsiglip-448-v2 | 4 | 0.436 | 0.438 | 0.438 | 0.435 | 0.441 | 1.000 | 1.000 | 1.000 | 1.000 | 4/5 |
| Cardiomegaly | medsiglip-448-v2 | 8 | 0.444 | 0.471 | 0.471 | 0.444 | 0.468 | 1.000 | 1.000 | 1.000 | 1.000 | 3/5 |
| Cardiomegaly | medsiglip-448-v2 | 16 | 0.467 | 0.473 | 0.477 | 0.472 | 0.468 | 1.000 | 1.000 | 1.000 | 1.000 | 6/4 |
| Cardiomegaly | rad-dino | 4 | 0.378 | 0.379 | 0.383 | 0.387 | 0.380 | 1.000 | 1.000 | 1.000 | 1.000 | 4/2 |
| Cardiomegaly | rad-dino | 8 | 0.394 | 0.391 | 0.392 | 0.390 | 0.396 | 1.000 | 0.949 | 1.000 | 0.863 | 6/6 |
| Cardiomegaly | rad-dino | 16 | 0.400 | 0.407 | 0.410 | 0.401 | 0.407 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 |
| Cardiomegaly | xraysiglip | 4 | 0.452 | 0.444 | 0.448 | 0.452 | 0.448 | 1.000 | 1.000 | 1.000 | 1.000 | 6/6 |
| Cardiomegaly | xraysiglip | 8 | 0.495 | 0.503 | 0.508 | 0.494 | 0.513 | 1.000 | 1.000 | 1.000 | 1.000 | 4/5 |
| Cardiomegaly | xraysiglip | 16 | 0.484 | 0.514 | 0.510 | 0.493 | 0.514 | 1.000 | 1.000 | 1.000 | 1.000 | 1/1 |
| Lung Opacity | medsiglip-448-v2 | 4 | 0.468 | 0.473 | 0.473 | 0.469 | 0.469 | 1.000 | 1.000 | 1.000 | 1.000 | 3/6 |
| Lung Opacity | medsiglip-448-v2 | 8 | 0.477 | 0.486 | 0.487 | 0.482 | 0.487 | 1.000 | 1.000 | 1.000 | 1.000 | 4/2 |
| Lung Opacity | medsiglip-448-v2 | 16 | 0.464 | 0.487 | 0.484 | 0.478 | 0.483 | 1.000 | 1.000 | 1.000 | 1.000 | 3/2 |
| Lung Opacity | rad-dino | 4 | 0.424 | 0.419 | 0.421 | 0.429 | 0.427 | 1.000 | 1.000 | 0.973 | 1.000 | 6/5 |
| Lung Opacity | rad-dino | 8 | 0.421 | 0.419 | 0.421 | 0.420 | 0.420 | 1.000 | 1.000 | 1.000 | 1.000 | 5/5 |
| Lung Opacity | rad-dino | 16 | 0.420 | 0.439 | 0.438 | 0.422 | 0.432 | 1.000 | 1.000 | 1.000 | 1.000 | 2/4 |
| Lung Opacity | xraysiglip | 4 | 0.475 | 0.464 | 0.473 | 0.473 | 0.464 | 1.000 | 1.000 | 1.000 | 1.000 | 6/5 |
| Lung Opacity | xraysiglip | 8 | 0.505 | 0.506 | 0.508 | 0.502 | 0.513 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 |
| Lung Opacity | xraysiglip | 16 | 0.492 | 0.500 | 0.502 | 0.493 | 0.489 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 |
| No Finding | medsiglip-448-v2 | 4 | 0.736 | 0.735 | 0.734 | 0.738 | 0.731 | 1.000 | 1.000 | 1.000 | 1.000 | 4/2 |
| No Finding | medsiglip-448-v2 | 8 | 0.733 | 0.742 | 0.741 | 0.736 | 0.735 | 1.000 | 1.000 | 1.000 | 1.000 | 3/3 |
| No Finding | medsiglip-448-v2 | 16 | 0.742 | 0.750 | 0.747 | 0.743 | 0.741 | 1.000 | 1.000 | 1.000 | 1.000 | 5/3 |
| No Finding | rad-dino | 4 | 0.675 | 0.674 | 0.675 | 0.682 | 0.679 | 1.000 | 1.000 | 1.000 | 1.000 | 5/3 |
| No Finding | rad-dino | 8 | 0.682 | 0.682 | 0.681 | 0.684 | 0.684 | 1.000 | 1.000 | 1.000 | 1.000 | 6/4 |
| No Finding | rad-dino | 16 | 0.698 | 0.691 | 0.694 | 0.701 | 0.701 | 0.809 | 1.000 | 0.738 | 1.000 | 6/4 |
| No Finding | xraysiglip | 4 | 0.751 | 0.756 | 0.756 | 0.754 | 0.754 | 1.000 | 1.000 | 1.000 | 1.000 | 4/3 |
| No Finding | xraysiglip | 8 | 0.766 | 0.762 | 0.765 | 0.766 | 0.769 | 1.000 | 1.000 | 1.000 | 1.000 | 5/3 |
| No Finding | xraysiglip | 16 | 0.753 | 0.764 | 0.767 | 0.758 | 0.763 | 1.000 | 1.000 | 1.000 | 1.000 | 1/3 |
| Pleural Effusion | medsiglip-448-v2 | 4 | 0.528 | 0.541 | 0.540 | 0.532 | 0.536 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 |
| Pleural Effusion | medsiglip-448-v2 | 8 | 0.620 | 0.614 | 0.614 | 0.623 | 0.614 | 1.000 | 1.000 | 1.000 | 1.000 | 6/5 |
| Pleural Effusion | medsiglip-448-v2 | 16 | 0.639 | 0.641 | 0.631 | 0.631 | 0.626 | 1.000 | 0.873 | 1.000 | 0.732 | 6/6 |
| Pleural Effusion | rad-dino | 4 | 0.441 | 0.437 | 0.439 | 0.441 | 0.445 | 1.000 | 1.000 | 1.000 | 1.000 | 4/3 |
| Pleural Effusion | rad-dino | 8 | 0.464 | 0.447 | 0.457 | 0.464 | 0.464 | 0.461 | 1.000 | 0.390 | 1.000 | 7/3 |
| Pleural Effusion | rad-dino | 16 | 0.497 | 0.484 | 0.484 | 0.508 | 0.515 | 0.508 | 1.000 | 0.321 | 1.000 | 6/2 |
| Pleural Effusion | xraysiglip | 4 | 0.574 | 0.579 | 0.579 | 0.582 | 0.578 | 1.000 | 1.000 | 1.000 | 1.000 | 3/3 |
| Pleural Effusion | xraysiglip | 8 | 0.640 | 0.630 | 0.638 | 0.644 | 0.638 | 1.000 | 1.000 | 1.000 | 1.000 | 4/6 |
| Pleural Effusion | xraysiglip | 16 | 0.656 | 0.666 | 0.663 | 0.652 | 0.664 | 1.000 | 1.000 | 1.000 | 1.000 | 5/4 |
| Support Devices | medsiglip-448-v2 | 4 | 0.669 | 0.679 | 0.679 | 0.683 | 0.675 | 1.000 | 1.000 | 1.000 | 1.000 | 2/1 |
| Support Devices | medsiglip-448-v2 | 8 | 0.705 | 0.705 | 0.708 | 0.702 | 0.706 | 1.000 | 1.000 | 1.000 | 1.000 | 5/7 |
| Support Devices | medsiglip-448-v2 | 16 | 0.736 | 0.732 | 0.743 | 0.733 | 0.737 | 1.000 | 1.000 | 1.000 | 1.000 | 4/5 |
| Support Devices | rad-dino | 4 | 0.500 | 0.484 | 0.492 | 0.510 | 0.509 | 0.894 | 1.000 | 0.664 | 1.000 | 5/3 |
| Support Devices | rad-dino | 8 | 0.533 | 0.504 | 0.500 | 0.542 | 0.540 | 0.129 | 1.000 | 0.021 | 1.000 | 7/2 |
| Support Devices | rad-dino | 16 | 0.556 | 0.523 | 0.515 | 0.556 | 0.556 | 0.012 | 1.000 | 0.000 | 1.000 | 9/7 |
| Support Devices | xraysiglip | 4 | 0.646 | 0.624 | 0.617 | 0.657 | 0.649 | 0.012 | 1.000 | 0.000 | 1.000 | 9/3 |
| Support Devices | xraysiglip | 8 | 0.770 | 0.743 | 0.742 | 0.773 | 0.773 | 0.059 | 1.000 | 0.005 | 1.000 | 8/3 |
| Support Devices | xraysiglip | 16 | 0.784 | 0.749 | 0.751 | 0.788 | 0.785 | 0.047 | 1.000 | 0.002 | 1.000 | 9/3 |

## Pre-registered rule: quantum-favourable labels

QSVM beta=1 significant (both Holm-adjusted p < 0.05) against BOTH linear and RBF in >= 2 of 3 encoders at the same q: **0** (label, q) combinations.

| q | label | encoders significant | encoders with 5/5 wins vs both | favourable |
|---|---|---|---|---|

Secondary, beta=0.25: favourable combinations **0**.

## Raw (uncorrected) one-sided p < 0.05 cells, real labels; expected by chance = 0.05 x cells

| qsvm | baseline | cells | raw sign-flip p<0.05 | raw bootstrap p<0.05 | expected |
|---|---|---|---|---|---|
| qsvm_bal | svm_linear_bal | 54 | 5 | 7 | 2.7 |
| qsvm_bal | svm_rbf_bal | 54 | 0 | 0 | 2.7 |
| qsvm_bal | svm_rbf_cv | 54 | 1 | 2 | 2.7 |
| qsvm_bal_b0.25 | svm_linear_bal | 54 | 1 | 3 | 2.7 |
| qsvm_bal_b0.25 | svm_rbf_bal | 54 | 3 | 4 | 2.7 |
| qsvm_bal_b0.25 | svm_rbf_cv | 54 | 0 | 1 | 2.7 |

## Significant / all-seeds-win cells by comparison

| qsvm | baseline | cells | Holm-significant | 5/5 wins (uncorrected, p=1/32) | mean delta F1 |
|---|---|---|---|---|---|
| qsvm_bal | svm_linear_bal | 54 | 3 | 0 | +0.0004 |
| qsvm_bal | svm_rbf_bal | 54 | 0 | 0 | -0.0028 |
| qsvm_bal | svm_rbf_cv | 54 | 0 | 0 | -0.0039 |
| qsvm_bal_b0.25 | svm_linear_bal | 54 | 0 | 0 | -0.0007 |
| qsvm_bal_b0.25 | svm_rbf_bal | 54 | 0 | 0 | -0.0040 |
| qsvm_bal_b0.25 | svm_rbf_cv | 54 | 0 | 0 | -0.0050 |

## Geometry per label (q=8 unless stated; mean over seeds)

| label | encoder | q | g(RBF to Q) | s_Q | s_RBF | s_Q/s_RBF | KTA_Q | KTA_RBF | r = s_RBF/(g^2 s_Q) |
|---|---|---|---|---|---|---|---|---|---|
| Atelectasis | medsiglip-448-v2 | 4 | 1.34 | 1.9 | 3.0 | 0.65 | 0.1045 | 0.0872 | 0.852 |
| Atelectasis | medsiglip-448-v2 | 8 | 1.17 | 3.4 | 4.0 | 0.85 | 0.0973 | 0.0834 | 0.865 |
| Atelectasis | medsiglip-448-v2 | 16 | 0.97 | 6.7 | 5.0 | 1.33 | 0.0806 | 0.0739 | 0.810 |
| Atelectasis | rad-dino | 4 | 1.38 | 1.7 | 2.7 | 0.62 | 0.0461 | 0.0437 | 0.825 |
| Atelectasis | rad-dino | 8 | 1.20 | 2.9 | 3.5 | 0.83 | 0.0452 | 0.0401 | 0.823 |
| Atelectasis | rad-dino | 16 | 1.09 | 5.5 | 4.2 | 1.30 | 0.0460 | 0.0397 | 0.642 |
| Atelectasis | xraysiglip | 4 | 1.32 | 2.0 | 3.2 | 0.64 | 0.1043 | 0.0855 | 0.895 |
| Atelectasis | xraysiglip | 8 | 1.18 | 3.9 | 4.6 | 0.85 | 0.1081 | 0.0948 | 0.840 |
| Atelectasis | xraysiglip | 16 | 1.04 | 6.5 | 5.4 | 1.21 | 0.0890 | 0.0857 | 0.765 |
| Cardiomegaly | medsiglip-448-v2 | 4 | 1.36 | 2.1 | 3.1 | 0.69 | 0.0959 | 0.0844 | 0.797 |
| Cardiomegaly | medsiglip-448-v2 | 8 | 1.18 | 3.5 | 4.1 | 0.86 | 0.0914 | 0.0819 | 0.846 |
| Cardiomegaly | medsiglip-448-v2 | 16 | 0.97 | 6.7 | 5.1 | 1.31 | 0.0772 | 0.0729 | 0.805 |
| Cardiomegaly | rad-dino | 4 | 1.39 | 1.6 | 2.7 | 0.60 | 0.0437 | 0.0399 | 0.859 |
| Cardiomegaly | rad-dino | 8 | 1.20 | 2.7 | 3.1 | 0.86 | 0.0415 | 0.0352 | 0.802 |
| Cardiomegaly | rad-dino | 16 | 1.09 | 5.2 | 3.7 | 1.39 | 0.0414 | 0.0339 | 0.601 |
| Cardiomegaly | xraysiglip | 4 | 1.32 | 2.3 | 3.4 | 0.66 | 0.0998 | 0.0844 | 0.869 |
| Cardiomegaly | xraysiglip | 8 | 1.19 | 4.0 | 4.6 | 0.86 | 0.1030 | 0.0932 | 0.821 |
| Cardiomegaly | xraysiglip | 16 | 1.04 | 6.6 | 5.4 | 1.22 | 0.0890 | 0.0869 | 0.757 |
| Lung Opacity | medsiglip-448-v2 | 4 | 1.36 | 1.6 | 2.4 | 0.67 | 0.0881 | 0.0738 | 0.809 |
| Lung Opacity | medsiglip-448-v2 | 8 | 1.18 | 2.9 | 3.4 | 0.85 | 0.0796 | 0.0681 | 0.846 |
| Lung Opacity | medsiglip-448-v2 | 16 | 0.97 | 5.8 | 4.5 | 1.31 | 0.0668 | 0.0613 | 0.807 |
| Lung Opacity | rad-dino | 4 | 1.33 | 1.5 | 2.3 | 0.66 | 0.0377 | 0.0355 | 0.846 |
| Lung Opacity | rad-dino | 8 | 1.20 | 2.4 | 2.8 | 0.85 | 0.0369 | 0.0331 | 0.797 |
| Lung Opacity | rad-dino | 16 | 1.11 | 4.7 | 3.5 | 1.32 | 0.0368 | 0.0312 | 0.613 |
| Lung Opacity | xraysiglip | 4 | 1.32 | 1.9 | 2.8 | 0.68 | 0.0832 | 0.0672 | 0.851 |
| Lung Opacity | xraysiglip | 8 | 1.19 | 3.4 | 3.9 | 0.86 | 0.0836 | 0.0736 | 0.822 |
| Lung Opacity | xraysiglip | 16 | 1.04 | 5.7 | 4.7 | 1.22 | 0.0723 | 0.0694 | 0.762 |
| No Finding | medsiglip-448-v2 | 4 | 1.35 | 2.3 | 3.3 | 0.72 | 0.2720 | 0.2256 | 0.767 |
| No Finding | medsiglip-448-v2 | 8 | 1.17 | 4.1 | 5.2 | 0.78 | 0.2376 | 0.1981 | 0.932 |
| No Finding | medsiglip-448-v2 | 16 | 0.98 | 7.8 | 7.4 | 1.05 | 0.1978 | 0.1724 | 0.997 |
| No Finding | rad-dino | 4 | 1.42 | 2.0 | 2.4 | 0.83 | 0.1418 | 0.1259 | 0.610 |
| No Finding | rad-dino | 8 | 1.22 | 3.2 | 3.9 | 0.82 | 0.1291 | 0.1083 | 0.814 |
| No Finding | rad-dino | 16 | 1.11 | 5.7 | 5.7 | 1.00 | 0.1175 | 0.0953 | 0.812 |
| No Finding | xraysiglip | 4 | 1.32 | 2.3 | 3.4 | 0.68 | 0.2831 | 0.2262 | 0.846 |
| No Finding | xraysiglip | 8 | 1.19 | 4.3 | 5.5 | 0.78 | 0.2649 | 0.2263 | 0.909 |
| No Finding | xraysiglip | 16 | 1.04 | 7.1 | 7.2 | 0.99 | 0.2397 | 0.2201 | 0.939 |
| Pleural Effusion | medsiglip-448-v2 | 4 | 1.35 | 2.2 | 3.4 | 0.64 | 0.1899 | 0.1489 | 0.866 |
| Pleural Effusion | medsiglip-448-v2 | 8 | 1.17 | 4.2 | 4.9 | 0.85 | 0.1771 | 0.1485 | 0.861 |
| Pleural Effusion | medsiglip-448-v2 | 16 | 0.97 | 7.5 | 6.2 | 1.22 | 0.1378 | 0.1313 | 0.867 |
| Pleural Effusion | rad-dino | 4 | 1.35 | 2.2 | 3.2 | 0.68 | 0.0689 | 0.0701 | 0.807 |
| Pleural Effusion | rad-dino | 8 | 1.20 | 3.6 | 4.3 | 0.84 | 0.0689 | 0.0651 | 0.815 |
| Pleural Effusion | rad-dino | 16 | 1.12 | 6.4 | 5.0 | 1.28 | 0.0731 | 0.0613 | 0.633 |
| Pleural Effusion | xraysiglip | 4 | 1.32 | 2.6 | 3.9 | 0.67 | 0.2070 | 0.1701 | 0.859 |
| Pleural Effusion | xraysiglip | 8 | 1.19 | 4.8 | 5.7 | 0.84 | 0.1957 | 0.1683 | 0.845 |
| Pleural Effusion | xraysiglip | 16 | 1.04 | 7.6 | 6.7 | 1.14 | 0.1525 | 0.1511 | 0.812 |
| Support Devices | medsiglip-448-v2 | 4 | 1.36 | 3.5 | 4.3 | 0.83 | 0.2159 | 0.1896 | 0.655 |
| Support Devices | medsiglip-448-v2 | 8 | 1.18 | 5.2 | 5.8 | 0.89 | 0.1876 | 0.1698 | 0.813 |
| Support Devices | medsiglip-448-v2 | 16 | 0.98 | 8.7 | 7.5 | 1.17 | 0.1561 | 0.1553 | 0.900 |
| Support Devices | rad-dino | 4 | 1.38 | 2.5 | 3.7 | 0.68 | 0.0991 | 0.1018 | 0.775 |
| Support Devices | rad-dino | 8 | 1.20 | 4.0 | 4.6 | 0.86 | 0.0981 | 0.0883 | 0.801 |
| Support Devices | rad-dino | 16 | 1.11 | 6.7 | 5.5 | 1.23 | 0.0956 | 0.0738 | 0.666 |
| Support Devices | xraysiglip | 4 | 1.31 | 4.1 | 4.8 | 0.85 | 0.1970 | 0.1909 | 0.685 |
| Support Devices | xraysiglip | 8 | 1.18 | 6.2 | 6.7 | 0.92 | 0.2085 | 0.2054 | 0.776 |
| Support Devices | xraysiglip | 16 | 1.04 | 8.8 | 7.8 | 1.13 | 0.1771 | 0.1889 | 0.821 |

Top-3 labels by mean r at q = 8 (over encoders and seeds): No Finding, Atelectasis, Pleural Effusion.

| label | mean r (q=8) |
|---|---|
| No Finding | 0.885 |
| Atelectasis | 0.842 |
| Pleural Effusion | 0.840 |
| Cardiomegaly | 0.823 |
| Lung Opacity | 0.821 |
| Support Devices | 0.796 |

## Permuted-label null (qsvm_bal, linear, RBF)

Raw one-sided p < 0.05 on permuted labels (sign-flip / bootstrap / two-sided sign-flip) per baseline: svm_linear_bal: 3/3/7 of 54; svm_rbf_bal: 4/4/3 of 54

Rows: 1620. Favourable (label, q) combinations on permuted labels: 0. Holm-significant comparisons: 2 of 108.
Cells (label, encoder, q) with 5/5 wins over BOTH baselines: real labels 0 / 54; permuted labels 0 / 54.
Mean delta F1 QSVM minus linear / RBF, real: +0.0004 / -0.0028; permuted: -0.0100 / -0.0031.

## S1 trained kernel on the top-3 labels (q = 8, seeds 0-4)

| label | encoder | baseline | trained F1 | baseline F1 | delta | wins | p_sf (1-sided, uncorrected) | p_boot | val KTA before->after | test KTA before->after | g before->after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Atelectasis | medsiglip-448-v2 | svm_linear_bal | 0.448 | 0.431 | +0.017 | 3/0/2 | 0.125 | 0.035 | 0.113->0.164 | 0.078->0.111 | 1.16->2.35 |
| Atelectasis | medsiglip-448-v2 | svm_rbf_bal | 0.448 | 0.446 | +0.003 | 4/0/1 | 0.438 | 0.364 | 0.113->0.164 | 0.078->0.111 | 1.16->2.35 |
| Atelectasis | medsiglip-448-v2 | qsvm_untrained_s1 | 0.448 | 0.451 | -0.003 | 3/0/2 | 0.562 | 0.560 | 0.113->0.164 | 0.078->0.111 | 1.16->2.35 |
| Atelectasis | rad-dino | svm_linear_bal | 0.386 | 0.399 | -0.013 | 1/0/4 | 0.844 | 0.886 | 0.046->0.066 | 0.054->0.065 | 1.19->1.87 |
| Atelectasis | rad-dino | svm_rbf_bal | 0.386 | 0.399 | -0.014 | 2/0/3 | 0.906 | 0.917 | 0.046->0.066 | 0.054->0.065 | 1.19->1.87 |
| Atelectasis | rad-dino | qsvm_untrained_s1 | 0.386 | 0.407 | -0.021 | 1/0/4 | 0.906 | 0.949 | 0.046->0.066 | 0.054->0.065 | 1.19->1.87 |
| Atelectasis | xraysiglip | svm_linear_bal | 0.471 | 0.465 | +0.005 | 2/0/3 | 0.250 | 0.232 | 0.119->0.200 | 0.077->0.123 | 1.18->2.33 |
| Atelectasis | xraysiglip | svm_rbf_bal | 0.471 | 0.447 | +0.023 | 4/0/1 | 0.094 | 0.007 | 0.119->0.200 | 0.077->0.123 | 1.18->2.33 |
| Atelectasis | xraysiglip | qsvm_untrained_s1 | 0.471 | 0.454 | +0.016 | 3/0/2 | 0.188 | 0.105 | 0.119->0.200 | 0.077->0.123 | 1.18->2.33 |
| No Finding | medsiglip-448-v2 | svm_linear_bal | 0.742 | 0.743 | -0.002 | 3/0/2 | 0.594 | 0.604 | 0.237->0.362 | 0.237->0.347 | 1.17->2.39 |
| No Finding | medsiglip-448-v2 | svm_rbf_bal | 0.742 | 0.737 | +0.005 | 3/0/2 | 0.406 | 0.314 | 0.237->0.362 | 0.237->0.347 | 1.17->2.39 |
| No Finding | medsiglip-448-v2 | qsvm_untrained_s1 | 0.742 | 0.738 | +0.004 | 2/0/3 | 0.438 | 0.285 | 0.237->0.362 | 0.237->0.347 | 1.17->2.39 |
| No Finding | rad-dino | svm_linear_bal | 0.687 | 0.685 | +0.002 | 3/0/2 | 0.344 | 0.367 | 0.138->0.218 | 0.143->0.219 | 1.25->2.20 |
| No Finding | rad-dino | svm_rbf_bal | 0.687 | 0.678 | +0.009 | 3/0/2 | 0.188 | 0.131 | 0.138->0.218 | 0.143->0.219 | 1.25->2.20 |
| No Finding | rad-dino | qsvm_untrained_s1 | 0.687 | 0.683 | +0.004 | 4/0/1 | 0.219 | 0.145 | 0.138->0.218 | 0.143->0.219 | 1.25->2.20 |
| No Finding | xraysiglip | svm_linear_bal | 0.770 | 0.771 | -0.001 | 2/0/3 | 0.531 | 0.557 | 0.269->0.410 | 0.286->0.414 | 1.19->2.36 |
| No Finding | xraysiglip | svm_rbf_bal | 0.770 | 0.769 | +0.001 | 3/0/2 | 0.406 | 0.446 | 0.269->0.410 | 0.286->0.414 | 1.19->2.36 |
| No Finding | xraysiglip | qsvm_untrained_s1 | 0.770 | 0.768 | +0.002 | 2/0/3 | 0.469 | 0.400 | 0.269->0.410 | 0.286->0.414 | 1.19->2.36 |
| Pleural Effusion | medsiglip-448-v2 | svm_linear_bal | 0.631 | 0.622 | +0.009 | 3/0/2 | 0.156 | 0.082 | 0.184->0.373 | 0.200->0.385 | 1.17->2.35 |
| Pleural Effusion | medsiglip-448-v2 | svm_rbf_bal | 0.631 | 0.632 | -0.001 | 2/0/3 | 0.531 | 0.546 | 0.184->0.373 | 0.200->0.385 | 1.17->2.35 |
| Pleural Effusion | medsiglip-448-v2 | qsvm_untrained_s1 | 0.631 | 0.630 | +0.001 | 1/0/4 | 0.500 | 0.491 | 0.184->0.373 | 0.200->0.385 | 1.17->2.35 |
| Pleural Effusion | rad-dino | svm_linear_bal | 0.446 | 0.453 | -0.006 | 1/0/4 | 0.938 | 0.976 | 0.090->0.131 | 0.075->0.118 | 1.20->1.92 |
| Pleural Effusion | rad-dino | svm_rbf_bal | 0.446 | 0.462 | -0.016 | 1/1/3 | 0.875 | 0.878 | 0.090->0.131 | 0.075->0.118 | 1.20->1.92 |
| Pleural Effusion | rad-dino | qsvm_untrained_s1 | 0.446 | 0.460 | -0.014 | 1/0/4 | 0.969 | 1.000 | 0.090->0.131 | 0.075->0.118 | 1.20->1.92 |
| Pleural Effusion | xraysiglip | svm_linear_bal | 0.634 | 0.644 | -0.009 | 1/0/4 | 0.969 | 0.994 | 0.206->0.411 | 0.216->0.426 | 1.18->2.41 |
| Pleural Effusion | xraysiglip | svm_rbf_bal | 0.634 | 0.645 | -0.011 | 2/1/2 | 0.812 | 0.888 | 0.206->0.411 | 0.216->0.426 | 1.18->2.41 |
| Pleural Effusion | xraysiglip | qsvm_untrained_s1 | 0.634 | 0.636 | -0.002 | 2/0/3 | 0.688 | 0.636 | 0.206->0.411 | 0.216->0.426 | 1.18->2.41 |

