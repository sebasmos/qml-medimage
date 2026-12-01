# 2026-11_rerun_v2: summary

3190 rows, 33 (encoder, q) cells, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Raw kernels (unit diagonal, no trace normalisation) on both train and test; features: paper split, StandardScaler, seeded PCA-q, MinMax[-1, 1]. Positive class = Private. Mean over seeds unless stated.

## Averages over all (encoder, q) cells

| classifier | F1 | precision | recall | accuracy | AUC | collapse frac | train F1 | cells |
|---|---|---|---|---|---|---|---|---|
| qsvm_unbal | 0.2304 | 0.4679 | 0.1599 | 0.7128 | 0.6621 | 0.239 | 0.2724 | 33 |
| qsvm_bal | 0.5224 | 0.4432 | 0.6397 | 0.6449 | 0.6912 | 0.000 | 0.5756 | 33 |
| qsvm_bal_b0.25 | 0.5254 | 0.4477 | 0.6404 | 0.6478 | 0.6975 | 0.000 | 0.5379 | 33 |
| qsvm_paper_unbal | 0.4499 | 0.5271 | 0.4090 | 0.7107 | 0.6797 | 0.018 | 0.0000 | 11 |
| qsvm_paper_bal | 0.5197 | 0.4382 | 0.6411 | 0.6401 | 0.6903 | 0.000 | 0.2343 | 11 |
| svm_linear_unbal | 0.0503 | 0.0799 | 0.0385 | 0.7005 | 0.6438 | 0.873 | 0.0501 | 33 |
| svm_linear_bal | 0.5260 | 0.4455 | 0.6471 | 0.6450 | 0.6969 | 0.000 | 0.5384 | 33 |
| svm_rbf_unbal | 0.2748 | 0.5882 | 0.1897 | 0.7161 | 0.6646 | 0.048 | 0.3222 | 33 |
| svm_rbf_bal | 0.5218 | 0.4439 | 0.6361 | 0.6462 | 0.6895 | 0.000 | 0.5829 | 33 |
| svm_rbf_cv | 0.5281 | 0.4440 | 0.6570 | 0.6425 | 0.6957 | 0.000 | 0.5512 | 33 |
| logreg_bal | 0.5261 | 0.4458 | 0.6446 | 0.6466 | 0.6970 | 0.000 | 0.5386 | 33 |

(qsvm_paper_* exist for medsiglip-v2 only: 11 cells.)

## Averages per encoder (over its 11 q cells)

| encoder | classifier | mean F1 | collapse frac | train F1 |
|---|---|---|---|---|
| medsiglip-v2 | qsvm_unbal | 0.2781 | 0.182 | 0.3344 |
| medsiglip-v2 | qsvm_bal | 0.5292 | 0.000 | 0.5902 |
| medsiglip-v2 | qsvm_bal_b0.25 | 0.5330 | 0.000 | 0.5473 |
| medsiglip-v2 | qsvm_paper_unbal | 0.4499 | 0.018 | 0.0000 |
| medsiglip-v2 | qsvm_paper_bal | 0.5197 | 0.000 | 0.2343 |
| medsiglip-v2 | svm_linear_unbal | 0.1372 | 0.673 | 0.1371 |
| medsiglip-v2 | svm_linear_bal | 0.5337 | 0.000 | 0.5471 |
| medsiglip-v2 | svm_rbf_unbal | 0.3372 | 0.000 | 0.4015 |
| medsiglip-v2 | svm_rbf_bal | 0.5279 | 0.000 | 0.5983 |
| medsiglip-v2 | svm_rbf_cv | 0.5341 | 0.000 | 0.5614 |
| medsiglip-v2 | logreg_bal | 0.5313 | 0.000 | 0.5481 |
| rad-dino | qsvm_unbal | 0.2426 | 0.191 | 0.2793 |
| rad-dino | qsvm_bal | 0.5289 | 0.000 | 0.5733 |
| rad-dino | qsvm_bal_b0.25 | 0.5230 | 0.000 | 0.5358 |
| rad-dino | svm_linear_unbal | 0.0136 | 0.945 | 0.0133 |
| rad-dino | svm_linear_bal | 0.5209 | 0.000 | 0.5374 |
| rad-dino | svm_rbf_unbal | 0.2832 | 0.009 | 0.3256 |
| rad-dino | svm_rbf_bal | 0.5289 | 0.000 | 0.5792 |
| rad-dino | svm_rbf_cv | 0.5276 | 0.000 | 0.5554 |
| rad-dino | logreg_bal | 0.5238 | 0.000 | 0.5390 |
| vit-b32-timm | qsvm_unbal | 0.1706 | 0.345 | 0.2034 |
| vit-b32-timm | qsvm_bal | 0.5092 | 0.000 | 0.5634 |
| vit-b32-timm | qsvm_bal_b0.25 | 0.5203 | 0.000 | 0.5307 |
| vit-b32-timm | svm_linear_unbal | 0.0000 | 1.000 | 0.0000 |
| vit-b32-timm | svm_linear_bal | 0.5234 | 0.000 | 0.5307 |
| vit-b32-timm | svm_rbf_unbal | 0.2041 | 0.136 | 0.2395 |
| vit-b32-timm | svm_rbf_bal | 0.5085 | 0.000 | 0.5713 |
| vit-b32-timm | svm_rbf_cv | 0.5226 | 0.000 | 0.5368 |
| vit-b32-timm | logreg_bal | 0.5230 | 0.000 | 0.5288 |

## medsiglip-v2: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | qsvm_paper_unbal | qsvm_paper_bal | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.000 | 0.501 | 0.507 | 0.319 | 0.500 | 0.000 | 0.504 | 0.288 | 0.491 | 0.504 | 0.503 |
| 3 | 0.019 | 0.495 | 0.504 | 0.368 | 0.498 | 0.000 | 0.503 | 0.283 | 0.494 | 0.505 | 0.504 |
| 4 | 0.240 | 0.506 | 0.508 | 0.432 | 0.501 | 0.000 | 0.512 | 0.296 | 0.498 | 0.499 | 0.508 |
| 5 | 0.258 | 0.520 | 0.523 | 0.436 | 0.507 | 0.000 | 0.524 | 0.287 | 0.510 | 0.520 | 0.519 |
| 6 | 0.281 | 0.517 | 0.522 | 0.436 | 0.514 | 0.000 | 0.520 | 0.304 | 0.509 | 0.513 | 0.516 |
| 8 | 0.326 | 0.523 | 0.523 | 0.466 | 0.523 | 0.032 | 0.526 | 0.339 | 0.527 | 0.530 | 0.524 |
| 9 | 0.330 | 0.546 | 0.536 | 0.465 | 0.527 | 0.035 | 0.535 | 0.336 | 0.550 | 0.543 | 0.536 |
| 10 | 0.378 | 0.550 | 0.557 | 0.506 | 0.535 | 0.346 | 0.564 | 0.376 | 0.550 | 0.561 | 0.553 |
| 11 | 0.410 | 0.549 | 0.559 | 0.514 | 0.538 | 0.353 | 0.560 | 0.399 | 0.553 | 0.561 | 0.558 |
| 12 | 0.405 | 0.565 | 0.557 | 0.511 | 0.537 | 0.357 | 0.558 | 0.401 | 0.568 | 0.574 | 0.554 |
| 16 | 0.412 | 0.550 | 0.566 | 0.495 | 0.536 | 0.387 | 0.564 | 0.400 | 0.554 | 0.566 | 0.568 |

### medsiglip-v2: collapse fraction per q

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | qsvm_paper_unbal | qsvm_paper_bal | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | 0.0 | 0.0 | 0.2 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 3 | 0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 11 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### medsiglip-v2: training-set F1 per q (QSVM variants)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | qsvm_paper_unbal | qsvm_paper_bal |
|---|---|---|---|---|---|
| 2 | 0.001 | 0.512 | 0.511 | 0.000 | 0.234 |
| 3 | 0.035 | 0.515 | 0.513 | 0.000 | 0.234 |
| 4 | 0.251 | 0.519 | 0.517 | 0.000 | 0.234 |
| 5 | 0.275 | 0.536 | 0.523 | 0.000 | 0.234 |
| 6 | 0.317 | 0.553 | 0.528 | 0.000 | 0.234 |
| 8 | 0.369 | 0.586 | 0.546 | 0.000 | 0.234 |
| 9 | 0.397 | 0.601 | 0.555 | 0.000 | 0.234 |
| 10 | 0.458 | 0.633 | 0.576 | 0.000 | 0.234 |
| 11 | 0.484 | 0.650 | 0.580 | 0.000 | 0.234 |
| 12 | 0.503 | 0.663 | 0.582 | 0.000 | 0.234 |
| 16 | 0.587 | 0.725 | 0.589 | 0.000 | 0.234 |

## rad-dino: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.005 | 0.466 | 0.466 | 0.000 | 0.473 | 0.151 | 0.470 | 0.478 | 0.482 |
| 3 | 0.095 | 0.506 | 0.508 | 0.000 | 0.513 | 0.217 | 0.511 | 0.510 | 0.511 |
| 4 | 0.194 | 0.522 | 0.514 | 0.000 | 0.513 | 0.259 | 0.533 | 0.529 | 0.523 |
| 5 | 0.195 | 0.528 | 0.527 | 0.000 | 0.528 | 0.268 | 0.528 | 0.531 | 0.536 |
| 6 | 0.229 | 0.532 | 0.526 | 0.000 | 0.524 | 0.289 | 0.525 | 0.532 | 0.528 |
| 8 | 0.284 | 0.539 | 0.529 | 0.000 | 0.525 | 0.299 | 0.535 | 0.530 | 0.527 |
| 9 | 0.303 | 0.540 | 0.529 | 0.000 | 0.526 | 0.303 | 0.536 | 0.522 | 0.523 |
| 10 | 0.315 | 0.542 | 0.529 | 0.000 | 0.519 | 0.313 | 0.540 | 0.531 | 0.526 |
| 11 | 0.329 | 0.544 | 0.532 | 0.000 | 0.527 | 0.329 | 0.543 | 0.544 | 0.532 |
| 12 | 0.343 | 0.542 | 0.541 | 0.027 | 0.532 | 0.341 | 0.540 | 0.543 | 0.531 |
| 16 | 0.374 | 0.557 | 0.551 | 0.123 | 0.550 | 0.347 | 0.558 | 0.555 | 0.543 |

### rad-dino: collapse fraction per q

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.9 | 0.0 | 0.0 | 1.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| 3 | 0.5 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 | 0.3 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5 | 0.3 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 6 | 0.1 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 9 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 11 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 12 | 0.0 | 0.0 | 0.0 | 0.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### rad-dino: training-set F1 per q (QSVM variants)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 |
|---|---|---|---|
| 2 | 0.005 | 0.474 | 0.471 |
| 3 | 0.097 | 0.523 | 0.514 |
| 4 | 0.195 | 0.537 | 0.525 |
| 5 | 0.217 | 0.548 | 0.532 |
| 6 | 0.259 | 0.559 | 0.538 |
| 8 | 0.317 | 0.576 | 0.542 |
| 9 | 0.334 | 0.584 | 0.544 |
| 10 | 0.365 | 0.596 | 0.550 |
| 11 | 0.384 | 0.610 | 0.555 |
| 12 | 0.409 | 0.625 | 0.559 |
| 16 | 0.491 | 0.675 | 0.563 |

## vit-b32-timm: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.000 | 0.475 | 0.482 | 0.000 | 0.482 | 0.033 | 0.472 | 0.491 | 0.485 |
| 3 | 0.000 | 0.487 | 0.500 | 0.000 | 0.500 | 0.041 | 0.489 | 0.501 | 0.502 |
| 4 | 0.000 | 0.493 | 0.504 | 0.000 | 0.507 | 0.046 | 0.500 | 0.503 | 0.502 |
| 5 | 0.052 | 0.502 | 0.513 | 0.000 | 0.511 | 0.178 | 0.505 | 0.510 | 0.512 |
| 6 | 0.139 | 0.520 | 0.521 | 0.000 | 0.524 | 0.214 | 0.513 | 0.528 | 0.524 |
| 8 | 0.235 | 0.525 | 0.544 | 0.000 | 0.548 | 0.254 | 0.523 | 0.546 | 0.537 |
| 9 | 0.259 | 0.527 | 0.537 | 0.000 | 0.543 | 0.275 | 0.523 | 0.541 | 0.540 |
| 10 | 0.278 | 0.523 | 0.530 | 0.000 | 0.539 | 0.289 | 0.520 | 0.533 | 0.540 |
| 11 | 0.298 | 0.523 | 0.532 | 0.000 | 0.540 | 0.306 | 0.523 | 0.534 | 0.535 |
| 12 | 0.305 | 0.512 | 0.526 | 0.000 | 0.531 | 0.308 | 0.510 | 0.530 | 0.534 |
| 16 | 0.311 | 0.514 | 0.534 | 0.000 | 0.531 | 0.300 | 0.514 | 0.531 | 0.543 |

### vit-b32-timm: collapse fraction per q

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 |
| 3 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.6 | 0.0 | 0.0 | 0.0 |
| 4 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.4 | 0.0 | 0.0 | 0.0 |
| 5 | 0.5 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 6 | 0.3 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 9 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 11 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 12 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### vit-b32-timm: training-set F1 per q (QSVM variants)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 |
|---|---|---|---|
| 2 | 0.000 | 0.483 | 0.489 |
| 3 | 0.000 | 0.493 | 0.495 |
| 4 | 0.000 | 0.506 | 0.505 |
| 5 | 0.066 | 0.529 | 0.521 |
| 6 | 0.148 | 0.545 | 0.529 |
| 8 | 0.257 | 0.568 | 0.543 |
| 9 | 0.294 | 0.586 | 0.545 |
| 10 | 0.322 | 0.595 | 0.547 |
| 11 | 0.345 | 0.608 | 0.551 |
| 12 | 0.362 | 0.616 | 0.553 |
| 16 | 0.444 | 0.668 | 0.560 |

## Paired tests (test F1 over seeds, two-sided sign-flip p < 0.05)

### qsvm_unbal

- cells where qsvm_unbal beats a classical baseline at p < 0.05: 22: medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.240, p=0.004); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.258, p=0.004); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.281, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.294, p=0.004); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.295, p=0.004); rad-dino q=4 vs svm_linear_unbal (d=+0.194, p=0.016); rad-dino q=5 vs svm_linear_unbal (d=+0.195, p=0.016); rad-dino q=6 vs svm_linear_unbal (d=+0.229, p=0.004); rad-dino q=8 vs svm_linear_unbal (d=+0.284, p=0.002); rad-dino q=9 vs svm_linear_unbal (d=+0.303, p=0.002); rad-dino q=10 vs svm_linear_unbal (d=+0.315, p=0.002); rad-dino q=11 vs svm_linear_unbal (d=+0.329, p=0.002); rad-dino q=12 vs svm_linear_unbal (d=+0.316, p=0.002); rad-dino q=16 vs svm_linear_unbal (d=+0.251, p=0.002); rad-dino q=16 vs svm_rbf_unbal (d=+0.027, p=0.023); vit-b32-timm q=6 vs svm_linear_unbal (d=+0.139, p=0.016); vit-b32-timm q=8 vs svm_linear_unbal (d=+0.235, p=0.002); vit-b32-timm q=9 vs svm_linear_unbal (d=+0.259, p=0.002); vit-b32-timm q=10 vs svm_linear_unbal (d=+0.278, p=0.002); vit-b32-timm q=11 vs svm_linear_unbal (d=+0.298, p=0.002); vit-b32-timm q=12 vs svm_linear_unbal (d=+0.305, p=0.002); vit-b32-timm q=16 vs svm_linear_unbal (d=+0.311, p=0.002)
- cells where qsvm_unbal loses to a classical baseline at p < 0.05: 143 of 198

  - vs svm_linear_bal: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 33 / 33 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16, rad-dino q=2, rad-dino q=3, rad-dino q=4, rad-dino q=5, rad-dino q=6, rad-dino q=8, rad-dino q=9, rad-dino q=10, rad-dino q=11, rad-dino q=12, rad-dino q=16, vit-b32-timm q=2, vit-b32-timm q=3, vit-b32-timm q=4, vit-b32-timm q=5, vit-b32-timm q=6, vit-b32-timm q=8, vit-b32-timm q=9, vit-b32-timm q=10, vit-b32-timm q=11, vit-b32-timm q=12, vit-b32-timm q=16); mean delta over cells -0.2955; paired wins/ties/losses summed 0/0/330
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 33 / 33 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16, rad-dino q=2, rad-dino q=3, rad-dino q=4, rad-dino q=5, rad-dino q=6, rad-dino q=8, rad-dino q=9, rad-dino q=10, rad-dino q=11, rad-dino q=12, rad-dino q=16, vit-b32-timm q=2, vit-b32-timm q=3, vit-b32-timm q=4, vit-b32-timm q=5, vit-b32-timm q=6, vit-b32-timm q=8, vit-b32-timm q=9, vit-b32-timm q=10, vit-b32-timm q=11, vit-b32-timm q=12, vit-b32-timm q=16); mean delta over cells -0.2977; paired wins/ties/losses summed 0/0/330

### qsvm_bal

- cells where qsvm_bal beats a classical baseline at p < 0.05: 68: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.501, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.213, p=0.002); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.495, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.213, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.506, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.210, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.520, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.233, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.517, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.213, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.491, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.184, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.510, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.210, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.204, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.173, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.197, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.151, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.208, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.164, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.162, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.150, p=0.002); rad-dino q=2 vs svm_linear_unbal (d=+0.466, p=0.002); rad-dino q=2 vs svm_rbf_unbal (d=+0.316, p=0.002); rad-dino q=3 vs svm_linear_unbal (d=+0.506, p=0.002); rad-dino q=3 vs svm_rbf_unbal (d=+0.288, p=0.002); rad-dino q=4 vs svm_linear_unbal (d=+0.522, p=0.002); rad-dino q=4 vs svm_rbf_unbal (d=+0.263, p=0.002); rad-dino q=5 vs svm_linear_unbal (d=+0.528, p=0.002); rad-dino q=5 vs svm_rbf_unbal (d=+0.260, p=0.002); rad-dino q=6 vs svm_linear_unbal (d=+0.532, p=0.002); rad-dino q=6 vs svm_rbf_unbal (d=+0.243, p=0.002); rad-dino q=8 vs svm_linear_unbal (d=+0.539, p=0.002); rad-dino q=8 vs svm_rbf_unbal (d=+0.239, p=0.002); rad-dino q=9 vs svm_linear_unbal (d=+0.540, p=0.002); rad-dino q=9 vs svm_rbf_unbal (d=+0.237, p=0.002); rad-dino q=9 vs svm_rbf_cv (d=+0.018, p=0.010); rad-dino q=10 vs svm_linear_unbal (d=+0.542, p=0.002); rad-dino q=10 vs svm_rbf_unbal (d=+0.230, p=0.002); rad-dino q=11 vs svm_linear_unbal (d=+0.544, p=0.002); rad-dino q=11 vs svm_rbf_unbal (d=+0.216, p=0.002); rad-dino q=12 vs svm_linear_unbal (d=+0.515, p=0.002); rad-dino q=12 vs svm_rbf_unbal (d=+0.201, p=0.002); rad-dino q=16 vs svm_linear_unbal (d=+0.434, p=0.002); rad-dino q=16 vs svm_rbf_unbal (d=+0.210, p=0.002); vit-b32-timm q=2 vs svm_linear_unbal (d=+0.475, p=0.002); vit-b32-timm q=2 vs svm_rbf_unbal (d=+0.442, p=0.002); vit-b32-timm q=3 vs svm_linear_unbal (d=+0.487, p=0.002); vit-b32-timm q=3 vs svm_rbf_unbal (d=+0.447, p=0.002); vit-b32-timm q=4 vs svm_linear_unbal (d=+0.493, p=0.002); vit-b32-timm q=4 vs svm_rbf_unbal (d=+0.447, p=0.002); vit-b32-timm q=5 vs svm_linear_unbal (d=+0.502, p=0.002); vit-b32-timm q=5 vs svm_rbf_unbal (d=+0.324, p=0.002); vit-b32-timm q=6 vs svm_linear_unbal (d=+0.520, p=0.002); vit-b32-timm q=6 vs svm_rbf_unbal (d=+0.305, p=0.002); vit-b32-timm q=6 vs svm_rbf_bal (d=+0.007, p=0.039); vit-b32-timm q=8 vs svm_linear_unbal (d=+0.525, p=0.002); vit-b32-timm q=8 vs svm_rbf_unbal (d=+0.270, p=0.002); vit-b32-timm q=9 vs svm_linear_unbal (d=+0.527, p=0.002); vit-b32-timm q=9 vs svm_rbf_unbal (d=+0.252, p=0.002); vit-b32-timm q=10 vs svm_linear_unbal (d=+0.523, p=0.002); vit-b32-timm q=10 vs svm_rbf_unbal (d=+0.234, p=0.002); vit-b32-timm q=11 vs svm_linear_unbal (d=+0.523, p=0.002); vit-b32-timm q=11 vs svm_rbf_unbal (d=+0.217, p=0.002); vit-b32-timm q=12 vs svm_linear_unbal (d=+0.512, p=0.002); vit-b32-timm q=12 vs svm_rbf_unbal (d=+0.204, p=0.002); vit-b32-timm q=16 vs svm_linear_unbal (d=+0.514, p=0.002); vit-b32-timm q=16 vs svm_rbf_unbal (d=+0.214, p=0.002)
- cells where qsvm_bal loses to a classical baseline at p < 0.05: 16 of 198

  - vs svm_linear_bal: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 5 / 33 cells (medsiglip-v2 q=10, rad-dino q=3, vit-b32-timm q=8, vit-b32-timm q=11, vit-b32-timm q=12); mean delta over cells -0.0036; paired wins/ties/losses summed 140/3/187
  - vs svm_rbf_cv: wins at p<0.05 in 1 / 33 cells (rad-dino q=9); losses at p<0.05 in 5 / 33 cells (medsiglip-v2 q=10, vit-b32-timm q=2, vit-b32-timm q=3, vit-b32-timm q=8, vit-b32-timm q=12); mean delta over cells -0.0057; paired wins/ties/losses summed 137/5/188

### qsvm_bal_b0.25

- cells where qsvm_bal_b0.25 beats a classical baseline at p < 0.05: 70: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.507, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.218, p=0.002); medsiglip-v2 q=2 vs svm_rbf_bal (d=+0.015, p=0.031); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.504, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.222, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.508, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.212, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.523, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.236, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.522, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.217, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.492, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.185, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.501, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.200, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.212, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.181, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.207, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.161, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.200, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.156, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.179, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.167, p=0.002); rad-dino q=2 vs svm_linear_unbal (d=+0.466, p=0.002); rad-dino q=2 vs svm_rbf_unbal (d=+0.315, p=0.002); rad-dino q=3 vs svm_linear_unbal (d=+0.508, p=0.002); rad-dino q=3 vs svm_rbf_unbal (d=+0.291, p=0.002); rad-dino q=4 vs svm_linear_unbal (d=+0.514, p=0.002); rad-dino q=4 vs svm_rbf_unbal (d=+0.255, p=0.002); rad-dino q=5 vs svm_linear_unbal (d=+0.527, p=0.002); rad-dino q=5 vs svm_rbf_unbal (d=+0.259, p=0.002); rad-dino q=6 vs svm_linear_unbal (d=+0.526, p=0.002); rad-dino q=6 vs svm_rbf_unbal (d=+0.237, p=0.002); rad-dino q=8 vs svm_linear_unbal (d=+0.529, p=0.002); rad-dino q=8 vs svm_rbf_unbal (d=+0.230, p=0.002); rad-dino q=9 vs svm_linear_unbal (d=+0.529, p=0.002); rad-dino q=9 vs svm_rbf_unbal (d=+0.226, p=0.002); rad-dino q=10 vs svm_linear_unbal (d=+0.529, p=0.002); rad-dino q=10 vs svm_linear_bal (d=+0.010, p=0.033); rad-dino q=10 vs svm_rbf_unbal (d=+0.216, p=0.002); rad-dino q=11 vs svm_linear_unbal (d=+0.532, p=0.002); rad-dino q=11 vs svm_rbf_unbal (d=+0.203, p=0.002); rad-dino q=12 vs svm_linear_unbal (d=+0.514, p=0.002); rad-dino q=12 vs svm_rbf_unbal (d=+0.200, p=0.002); rad-dino q=16 vs svm_linear_unbal (d=+0.428, p=0.002); rad-dino q=16 vs svm_rbf_unbal (d=+0.205, p=0.002); vit-b32-timm q=2 vs svm_linear_unbal (d=+0.482, p=0.002); vit-b32-timm q=2 vs svm_rbf_unbal (d=+0.449, p=0.002); vit-b32-timm q=3 vs svm_linear_unbal (d=+0.500, p=0.002); vit-b32-timm q=3 vs svm_rbf_unbal (d=+0.459, p=0.002); vit-b32-timm q=4 vs svm_linear_unbal (d=+0.504, p=0.002); vit-b32-timm q=4 vs svm_rbf_unbal (d=+0.458, p=0.002); vit-b32-timm q=5 vs svm_linear_unbal (d=+0.513, p=0.002); vit-b32-timm q=5 vs svm_rbf_unbal (d=+0.335, p=0.002); vit-b32-timm q=6 vs svm_linear_unbal (d=+0.521, p=0.002); vit-b32-timm q=6 vs svm_rbf_unbal (d=+0.307, p=0.002); vit-b32-timm q=8 vs svm_linear_unbal (d=+0.544, p=0.002); vit-b32-timm q=8 vs svm_rbf_unbal (d=+0.290, p=0.002); vit-b32-timm q=8 vs svm_rbf_bal (d=+0.021, p=0.010); vit-b32-timm q=9 vs svm_linear_unbal (d=+0.537, p=0.002); vit-b32-timm q=9 vs svm_rbf_unbal (d=+0.262, p=0.002); vit-b32-timm q=10 vs svm_linear_unbal (d=+0.530, p=0.002); vit-b32-timm q=10 vs svm_rbf_unbal (d=+0.241, p=0.002); vit-b32-timm q=11 vs svm_linear_unbal (d=+0.532, p=0.002); vit-b32-timm q=11 vs svm_rbf_unbal (d=+0.226, p=0.002); vit-b32-timm q=12 vs svm_linear_unbal (d=+0.526, p=0.002); vit-b32-timm q=12 vs svm_rbf_unbal (d=+0.218, p=0.002); vit-b32-timm q=16 vs svm_linear_unbal (d=+0.534, p=0.002); vit-b32-timm q=16 vs svm_rbf_unbal (d=+0.234, p=0.002); vit-b32-timm q=16 vs svm_rbf_bal (d=+0.020, p=0.033)
- cells where qsvm_bal_b0.25 loses to a classical baseline at p < 0.05: 4 of 198

  - vs svm_linear_bal: wins at p<0.05 in 1 / 33 cells (rad-dino q=10); losses at p<0.05 in 0 / 33 cells; mean delta over cells -0.0006; paired wins/ties/losses summed 142/16/172
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 1 / 33 cells (rad-dino q=2); mean delta over cells -0.0027; paired wins/ties/losses summed 138/14/178

### qsvm_paper_unbal

- cells where qsvm_paper_unbal beats a classical baseline at p < 0.05: 21: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.319, p=0.008); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.368, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.085, p=0.004); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.432, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.136, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.436, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.148, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.436, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.131, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.434, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.127, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.430, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.129, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.161, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.130, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.161, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.115, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.155, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.111, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.108, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.095, p=0.002)
- cells where qsvm_paper_unbal loses to a classical baseline at p < 0.05: 43 of 66

  - vs svm_linear_bal: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 11 / 11 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0838; paired wins/ties/losses summed 7/1/102
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 11 / 11 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0842; paired wins/ties/losses summed 8/0/102

### qsvm_paper_bal

- cells where qsvm_paper_bal beats a classical baseline at p < 0.05: 22: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.500, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.212, p=0.002); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.498, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.215, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.501, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.205, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.507, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.220, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.514, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.210, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.491, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.184, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.491, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.191, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.190, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.159, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.185, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.139, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.181, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.136, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.149, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.136, p=0.002)
- cells where qsvm_paper_bal loses to a classical baseline at p < 0.05: 12 of 66

  - vs svm_linear_bal: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 4 / 11 cells (medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0140; paired wins/ties/losses summed 30/0/80
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 4 / 11 cells (medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0144; paired wins/ties/losses summed 33/0/77

## medsiglip-v2: stored pipeline (train / trace, test raw) next to the corrected raw kernels

| q | paper unbal | raw unbal | paper bal | raw bal |
|---|---|---|---|---|
| 2 | 0.319 (tr 0.00, col 0.2) | 0.000 (tr 0.00, col 1.0) | 0.500 (tr 0.23, col 0.0) | 0.501 (tr 0.51, col 0.0) |
| 3 | 0.368 (tr 0.00, col 0.0) | 0.019 (tr 0.03, col 0.8) | 0.498 (tr 0.23, col 0.0) | 0.495 (tr 0.51, col 0.0) |
| 4 | 0.432 (tr 0.00, col 0.0) | 0.240 (tr 0.25, col 0.1) | 0.501 (tr 0.23, col 0.0) | 0.506 (tr 0.52, col 0.0) |
| 5 | 0.436 (tr 0.00, col 0.0) | 0.258 (tr 0.28, col 0.1) | 0.507 (tr 0.23, col 0.0) | 0.520 (tr 0.54, col 0.0) |
| 6 | 0.436 (tr 0.00, col 0.0) | 0.281 (tr 0.32, col 0.0) | 0.514 (tr 0.23, col 0.0) | 0.517 (tr 0.55, col 0.0) |
| 8 | 0.466 (tr 0.00, col 0.0) | 0.326 (tr 0.37, col 0.0) | 0.523 (tr 0.23, col 0.0) | 0.523 (tr 0.59, col 0.0) |
| 9 | 0.465 (tr 0.00, col 0.0) | 0.330 (tr 0.40, col 0.0) | 0.527 (tr 0.23, col 0.0) | 0.546 (tr 0.60, col 0.0) |
| 10 | 0.506 (tr 0.00, col 0.0) | 0.378 (tr 0.46, col 0.0) | 0.535 (tr 0.23, col 0.0) | 0.550 (tr 0.63, col 0.0) |
| 11 | 0.514 (tr 0.00, col 0.0) | 0.410 (tr 0.48, col 0.0) | 0.538 (tr 0.23, col 0.0) | 0.549 (tr 0.65, col 0.0) |
| 12 | 0.511 (tr 0.00, col 0.0) | 0.405 (tr 0.50, col 0.0) | 0.537 (tr 0.23, col 0.0) | 0.565 (tr 0.66, col 0.0) |
| 16 | 0.495 (tr 0.00, col 0.0) | 0.412 (tr 0.59, col 0.0) | 0.536 (tr 0.23, col 0.0) | 0.550 (tr 0.72, col 0.0) |

