# 2026-11_rerun_v2: summary

3190 rows, 33 (encoder, q) cells, seeds [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]. Raw kernels (unit diagonal, no trace normalisation) on both train and test; features: paper split, StandardScaler, seeded PCA-q, MinMax[-1, 1]. Positive class = Private. Mean over seeds unless stated.

## Averages over all (encoder, q) cells

| classifier | F1 | precision | recall | accuracy | AUC | collapse frac | train F1 | cells |
|---|---|---|---|---|---|---|---|---|
| qsvm_unbal | 0.2062 | 0.4718 | 0.1403 | 0.7133 | 0.6712 | 0.248 | 0.2454 | 33 |
| qsvm_bal | 0.5319 | 0.4506 | 0.6533 | 0.6521 | 0.7026 | 0.000 | 0.5738 | 33 |
| qsvm_bal_b0.25 | 0.5354 | 0.4586 | 0.6497 | 0.6577 | 0.7075 | 0.000 | 0.5345 | 33 |
| qsvm_paper_unbal | 0.4587 | 0.5407 | 0.4082 | 0.7168 | 0.6933 | 0.000 | 0.0000 | 11 |
| qsvm_paper_bal | 0.5178 | 0.4318 | 0.6477 | 0.6344 | 0.6914 | 0.000 | 0.2794 | 11 |
| svm_linear_unbal | 0.0415 | 0.0636 | 0.0311 | 0.7016 | 0.6509 | 0.900 | 0.0411 | 33 |
| svm_linear_bal | 0.5358 | 0.4566 | 0.6552 | 0.6550 | 0.7074 | 0.000 | 0.5344 | 33 |
| svm_rbf_unbal | 0.2471 | 0.5375 | 0.1668 | 0.7151 | 0.6714 | 0.097 | 0.2951 | 33 |
| svm_rbf_bal | 0.5304 | 0.4520 | 0.6464 | 0.6536 | 0.6997 | 0.000 | 0.5803 | 33 |
| svm_rbf_cv | 0.5350 | 0.4503 | 0.6653 | 0.6489 | 0.7037 | 0.000 | 0.5519 | 33 |
| logreg_bal | 0.5357 | 0.4565 | 0.6526 | 0.6564 | 0.7086 | 0.000 | 0.5345 | 33 |

(qsvm_paper_* exist for medsiglip-v2 only: 11 cells.)

## Averages per encoder (over its 11 q cells)

| encoder | classifier | mean F1 | collapse frac | train F1 |
|---|---|---|---|---|
| medsiglip-v2 | qsvm_unbal | 0.2580 | 0.200 | 0.2957 |
| medsiglip-v2 | qsvm_bal | 0.5405 | 0.000 | 0.5875 |
| medsiglip-v2 | qsvm_bal_b0.25 | 0.5442 | 0.000 | 0.5420 |
| medsiglip-v2 | qsvm_paper_unbal | 0.4587 | 0.000 | 0.0000 |
| medsiglip-v2 | qsvm_paper_bal | 0.5178 | 0.000 | 0.2794 |
| medsiglip-v2 | svm_linear_unbal | 0.1181 | 0.718 | 0.1170 |
| medsiglip-v2 | svm_linear_bal | 0.5486 | 0.000 | 0.5418 |
| medsiglip-v2 | svm_rbf_unbal | 0.3284 | 0.000 | 0.3730 |
| medsiglip-v2 | svm_rbf_bal | 0.5394 | 0.000 | 0.5947 |
| medsiglip-v2 | svm_rbf_cv | 0.5428 | 0.000 | 0.5640 |
| medsiglip-v2 | logreg_bal | 0.5479 | 0.000 | 0.5426 |
| rad-dino | qsvm_unbal | 0.1992 | 0.182 | 0.2476 |
| rad-dino | qsvm_bal | 0.5324 | 0.000 | 0.5679 |
| rad-dino | qsvm_bal_b0.25 | 0.5355 | 0.000 | 0.5316 |
| rad-dino | svm_linear_unbal | 0.0063 | 0.982 | 0.0063 |
| rad-dino | svm_linear_bal | 0.5339 | 0.000 | 0.5323 |
| rad-dino | svm_rbf_unbal | 0.2241 | 0.055 | 0.2848 |
| rad-dino | svm_rbf_bal | 0.5307 | 0.000 | 0.5717 |
| rad-dino | svm_rbf_cv | 0.5380 | 0.000 | 0.5533 |
| rad-dino | logreg_bal | 0.5352 | 0.000 | 0.5342 |
| vit-b32-timm | qsvm_unbal | 0.1614 | 0.364 | 0.1927 |
| vit-b32-timm | qsvm_bal | 0.5228 | 0.000 | 0.5659 |
| vit-b32-timm | qsvm_bal_b0.25 | 0.5266 | 0.000 | 0.5298 |
| vit-b32-timm | svm_linear_unbal | 0.0000 | 1.000 | 0.0000 |
| vit-b32-timm | svm_linear_bal | 0.5250 | 0.000 | 0.5292 |
| vit-b32-timm | svm_rbf_unbal | 0.1889 | 0.236 | 0.2276 |
| vit-b32-timm | svm_rbf_bal | 0.5212 | 0.000 | 0.5745 |
| vit-b32-timm | svm_rbf_cv | 0.5241 | 0.000 | 0.5384 |
| vit-b32-timm | logreg_bal | 0.5241 | 0.000 | 0.5267 |

## medsiglip-v2: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | qsvm_paper_unbal | qsvm_paper_bal | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.000 | 0.509 | 0.513 | 0.354 | 0.498 | 0.000 | 0.512 | 0.272 | 0.502 | 0.503 | 0.509 |
| 3 | 0.000 | 0.514 | 0.513 | 0.413 | 0.497 | 0.000 | 0.517 | 0.266 | 0.507 | 0.502 | 0.517 |
| 4 | 0.130 | 0.514 | 0.517 | 0.427 | 0.501 | 0.000 | 0.521 | 0.267 | 0.511 | 0.515 | 0.519 |
| 5 | 0.232 | 0.525 | 0.521 | 0.441 | 0.504 | 0.000 | 0.527 | 0.288 | 0.523 | 0.527 | 0.526 |
| 6 | 0.242 | 0.529 | 0.524 | 0.430 | 0.509 | 0.000 | 0.527 | 0.298 | 0.533 | 0.530 | 0.527 |
| 8 | 0.324 | 0.541 | 0.548 | 0.476 | 0.519 | 0.000 | 0.556 | 0.329 | 0.539 | 0.545 | 0.561 |
| 9 | 0.326 | 0.549 | 0.558 | 0.475 | 0.521 | 0.000 | 0.561 | 0.328 | 0.547 | 0.553 | 0.568 |
| 10 | 0.379 | 0.568 | 0.575 | 0.508 | 0.532 | 0.250 | 0.583 | 0.389 | 0.565 | 0.575 | 0.580 |
| 11 | 0.398 | 0.568 | 0.572 | 0.508 | 0.538 | 0.342 | 0.574 | 0.392 | 0.568 | 0.571 | 0.574 |
| 12 | 0.405 | 0.570 | 0.572 | 0.511 | 0.538 | 0.341 | 0.580 | 0.401 | 0.574 | 0.579 | 0.576 |
| 16 | 0.402 | 0.559 | 0.573 | 0.503 | 0.539 | 0.366 | 0.577 | 0.382 | 0.563 | 0.571 | 0.569 |

### medsiglip-v2: collapse fraction per q

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | qsvm_paper_unbal | qsvm_paper_bal | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 3 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 11 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### medsiglip-v2: training-set F1 per q (QSVM variants)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | qsvm_paper_unbal | qsvm_paper_bal |
|---|---|---|---|---|---|
| 2 | 0.000 | 0.504 | 0.505 | 0.000 | 0.279 |
| 3 | 0.000 | 0.506 | 0.506 | 0.000 | 0.279 |
| 4 | 0.132 | 0.515 | 0.510 | 0.000 | 0.279 |
| 5 | 0.217 | 0.538 | 0.519 | 0.000 | 0.279 |
| 6 | 0.245 | 0.553 | 0.524 | 0.000 | 0.279 |
| 8 | 0.346 | 0.589 | 0.545 | 0.000 | 0.279 |
| 9 | 0.364 | 0.600 | 0.550 | 0.000 | 0.279 |
| 10 | 0.423 | 0.628 | 0.568 | 0.000 | 0.279 |
| 11 | 0.456 | 0.645 | 0.575 | 0.000 | 0.279 |
| 12 | 0.487 | 0.661 | 0.575 | 0.000 | 0.279 |
| 16 | 0.582 | 0.724 | 0.585 | 0.000 | 0.279 |

## rad-dino: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.000 | 0.488 | 0.496 | 0.000 | 0.498 | 0.093 | 0.486 | 0.491 | 0.502 |
| 3 | 0.036 | 0.497 | 0.500 | 0.000 | 0.492 | 0.140 | 0.500 | 0.516 | 0.508 |
| 4 | 0.132 | 0.519 | 0.518 | 0.000 | 0.514 | 0.203 | 0.513 | 0.523 | 0.518 |
| 5 | 0.173 | 0.526 | 0.521 | 0.000 | 0.520 | 0.209 | 0.522 | 0.534 | 0.521 |
| 6 | 0.183 | 0.534 | 0.533 | 0.000 | 0.528 | 0.213 | 0.527 | 0.532 | 0.530 |
| 8 | 0.232 | 0.544 | 0.551 | 0.000 | 0.549 | 0.243 | 0.544 | 0.548 | 0.546 |
| 9 | 0.243 | 0.544 | 0.549 | 0.000 | 0.552 | 0.238 | 0.547 | 0.555 | 0.549 |
| 10 | 0.258 | 0.545 | 0.555 | 0.000 | 0.553 | 0.254 | 0.548 | 0.556 | 0.552 |
| 11 | 0.283 | 0.553 | 0.555 | 0.000 | 0.552 | 0.260 | 0.545 | 0.549 | 0.551 |
| 12 | 0.290 | 0.557 | 0.554 | 0.000 | 0.555 | 0.280 | 0.557 | 0.560 | 0.558 |
| 16 | 0.362 | 0.549 | 0.558 | 0.070 | 0.558 | 0.332 | 0.549 | 0.556 | 0.552 |

### rad-dino: collapse fraction per q

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 |
| 3 | 0.6 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 4 | 0.2 | 0.0 | 0.0 | 1.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| 5 | 0.1 | 0.0 | 0.0 | 1.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| 6 | 0.1 | 0.0 | 0.0 | 1.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| 8 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 9 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 11 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 12 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.0 | 0.0 | 0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### rad-dino: training-set F1 per q (QSVM variants)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 |
|---|---|---|---|
| 2 | 0.000 | 0.478 | 0.470 |
| 3 | 0.034 | 0.503 | 0.493 |
| 4 | 0.128 | 0.535 | 0.524 |
| 5 | 0.178 | 0.539 | 0.530 |
| 6 | 0.200 | 0.549 | 0.531 |
| 8 | 0.285 | 0.573 | 0.540 |
| 9 | 0.303 | 0.583 | 0.544 |
| 10 | 0.340 | 0.593 | 0.546 |
| 11 | 0.365 | 0.604 | 0.551 |
| 12 | 0.393 | 0.618 | 0.554 |
| 16 | 0.499 | 0.673 | 0.565 |

## vit-b32-timm: mean test F1 per q (sd in cell_means.csv)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.000 | 0.488 | 0.490 | 0.000 | 0.489 | 0.017 | 0.489 | 0.494 | 0.484 |
| 3 | 0.000 | 0.494 | 0.497 | 0.000 | 0.492 | 0.008 | 0.497 | 0.490 | 0.497 |
| 4 | 0.000 | 0.509 | 0.505 | 0.000 | 0.511 | 0.017 | 0.510 | 0.502 | 0.502 |
| 5 | 0.051 | 0.530 | 0.532 | 0.000 | 0.529 | 0.140 | 0.525 | 0.527 | 0.531 |
| 6 | 0.079 | 0.525 | 0.531 | 0.000 | 0.524 | 0.171 | 0.523 | 0.524 | 0.530 |
| 8 | 0.214 | 0.535 | 0.534 | 0.000 | 0.531 | 0.263 | 0.524 | 0.538 | 0.533 |
| 9 | 0.229 | 0.537 | 0.538 | 0.000 | 0.535 | 0.262 | 0.532 | 0.541 | 0.534 |
| 10 | 0.267 | 0.538 | 0.536 | 0.000 | 0.536 | 0.282 | 0.534 | 0.535 | 0.530 |
| 11 | 0.297 | 0.531 | 0.540 | 0.000 | 0.541 | 0.305 | 0.528 | 0.534 | 0.537 |
| 12 | 0.306 | 0.533 | 0.545 | 0.000 | 0.540 | 0.303 | 0.535 | 0.532 | 0.541 |
| 16 | 0.331 | 0.531 | 0.545 | 0.000 | 0.547 | 0.310 | 0.536 | 0.547 | 0.547 |

### vit-b32-timm: collapse fraction per q

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 | svm_linear_unbal | svm_linear_bal | svm_rbf_unbal | svm_rbf_bal | svm_rbf_cv | logreg_bal |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.7 | 0.0 | 0.0 | 0.0 |
| 3 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.8 | 0.0 | 0.0 | 0.0 |
| 4 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.8 | 0.0 | 0.0 | 0.0 |
| 5 | 0.6 | 0.0 | 0.0 | 1.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 |
| 6 | 0.3 | 0.0 | 0.0 | 1.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| 8 | 0.1 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 9 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 10 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 11 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 12 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 16 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### vit-b32-timm: training-set F1 per q (QSVM variants)

| q | qsvm_unbal | qsvm_bal | qsvm_bal_b0.25 |
|---|---|---|---|
| 2 | 0.000 | 0.480 | 0.488 |
| 3 | 0.000 | 0.487 | 0.491 |
| 4 | 0.000 | 0.503 | 0.499 |
| 5 | 0.072 | 0.535 | 0.525 |
| 6 | 0.103 | 0.547 | 0.529 |
| 8 | 0.238 | 0.572 | 0.542 |
| 9 | 0.261 | 0.585 | 0.545 |
| 10 | 0.306 | 0.597 | 0.548 |
| 11 | 0.339 | 0.613 | 0.550 |
| 12 | 0.354 | 0.625 | 0.553 |
| 16 | 0.448 | 0.680 | 0.557 |

## Paired tests (test F1 over seeds, two-sided sign-flip p < 0.05)

### qsvm_unbal

- cells where qsvm_unbal beats a classical baseline at p < 0.05: 24: medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.130, p=0.008); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.232, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.242, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.324, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.326, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.020, p=0.016); rad-dino q=4 vs svm_linear_unbal (d=+0.132, p=0.008); rad-dino q=5 vs svm_linear_unbal (d=+0.173, p=0.004); rad-dino q=6 vs svm_linear_unbal (d=+0.183, p=0.004); rad-dino q=8 vs svm_linear_unbal (d=+0.232, p=0.002); rad-dino q=9 vs svm_linear_unbal (d=+0.243, p=0.002); rad-dino q=10 vs svm_linear_unbal (d=+0.258, p=0.002); rad-dino q=11 vs svm_linear_unbal (d=+0.283, p=0.002); rad-dino q=11 vs svm_rbf_unbal (d=+0.022, p=0.016); rad-dino q=12 vs svm_linear_unbal (d=+0.290, p=0.002); rad-dino q=16 vs svm_linear_unbal (d=+0.293, p=0.002); vit-b32-timm q=6 vs svm_linear_unbal (d=+0.079, p=0.016); vit-b32-timm q=8 vs svm_linear_unbal (d=+0.214, p=0.004); vit-b32-timm q=9 vs svm_linear_unbal (d=+0.229, p=0.002); vit-b32-timm q=10 vs svm_linear_unbal (d=+0.267, p=0.002); vit-b32-timm q=11 vs svm_linear_unbal (d=+0.297, p=0.002); vit-b32-timm q=12 vs svm_linear_unbal (d=+0.306, p=0.002); vit-b32-timm q=16 vs svm_linear_unbal (d=+0.331, p=0.002); vit-b32-timm q=16 vs svm_rbf_unbal (d=+0.021, p=0.008)
- cells where qsvm_unbal loses to a classical baseline at p < 0.05: 145 of 198

  - vs svm_linear_bal: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 33 / 33 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16, rad-dino q=2, rad-dino q=3, rad-dino q=4, rad-dino q=5, rad-dino q=6, rad-dino q=8, rad-dino q=9, rad-dino q=10, rad-dino q=11, rad-dino q=12, rad-dino q=16, vit-b32-timm q=2, vit-b32-timm q=3, vit-b32-timm q=4, vit-b32-timm q=5, vit-b32-timm q=6, vit-b32-timm q=8, vit-b32-timm q=9, vit-b32-timm q=10, vit-b32-timm q=11, vit-b32-timm q=12, vit-b32-timm q=16); mean delta over cells -0.3296; paired wins/ties/losses summed 0/0/330
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 33 / 33 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16, rad-dino q=2, rad-dino q=3, rad-dino q=4, rad-dino q=5, rad-dino q=6, rad-dino q=8, rad-dino q=9, rad-dino q=10, rad-dino q=11, rad-dino q=12, rad-dino q=16, vit-b32-timm q=2, vit-b32-timm q=3, vit-b32-timm q=4, vit-b32-timm q=5, vit-b32-timm q=6, vit-b32-timm q=8, vit-b32-timm q=9, vit-b32-timm q=10, vit-b32-timm q=11, vit-b32-timm q=12, vit-b32-timm q=16); mean delta over cells -0.3288; paired wins/ties/losses summed 0/0/330

### qsvm_bal

- cells where qsvm_bal beats a classical baseline at p < 0.05: 67: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.509, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.238, p=0.002); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.514, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.248, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.514, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.247, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.525, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.237, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.529, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.231, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.541, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.212, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.549, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.221, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.318, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.178, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.226, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.176, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.229, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.169, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.193, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.177, p=0.002); rad-dino q=2 vs svm_linear_unbal (d=+0.488, p=0.002); rad-dino q=2 vs svm_rbf_unbal (d=+0.395, p=0.002); rad-dino q=3 vs svm_linear_unbal (d=+0.497, p=0.002); rad-dino q=3 vs svm_rbf_unbal (d=+0.358, p=0.002); rad-dino q=4 vs svm_linear_unbal (d=+0.519, p=0.002); rad-dino q=4 vs svm_rbf_unbal (d=+0.316, p=0.002); rad-dino q=5 vs svm_linear_unbal (d=+0.526, p=0.002); rad-dino q=5 vs svm_rbf_unbal (d=+0.316, p=0.002); rad-dino q=6 vs svm_linear_unbal (d=+0.534, p=0.002); rad-dino q=6 vs svm_rbf_unbal (d=+0.321, p=0.002); rad-dino q=8 vs svm_linear_unbal (d=+0.544, p=0.002); rad-dino q=8 vs svm_rbf_unbal (d=+0.301, p=0.002); rad-dino q=9 vs svm_linear_unbal (d=+0.544, p=0.002); rad-dino q=9 vs svm_rbf_unbal (d=+0.306, p=0.002); rad-dino q=10 vs svm_linear_unbal (d=+0.545, p=0.002); rad-dino q=10 vs svm_rbf_unbal (d=+0.291, p=0.002); rad-dino q=11 vs svm_linear_unbal (d=+0.553, p=0.002); rad-dino q=11 vs svm_rbf_unbal (d=+0.293, p=0.002); rad-dino q=12 vs svm_linear_unbal (d=+0.557, p=0.002); rad-dino q=12 vs svm_rbf_unbal (d=+0.277, p=0.002); rad-dino q=16 vs svm_linear_unbal (d=+0.480, p=0.002); rad-dino q=16 vs svm_rbf_unbal (d=+0.217, p=0.002); vit-b32-timm q=2 vs svm_linear_unbal (d=+0.488, p=0.002); vit-b32-timm q=2 vs svm_rbf_unbal (d=+0.471, p=0.002); vit-b32-timm q=3 vs svm_linear_unbal (d=+0.494, p=0.002); vit-b32-timm q=3 vs svm_rbf_unbal (d=+0.486, p=0.002); vit-b32-timm q=4 vs svm_linear_unbal (d=+0.509, p=0.002); vit-b32-timm q=4 vs svm_rbf_unbal (d=+0.491, p=0.002); vit-b32-timm q=5 vs svm_linear_unbal (d=+0.530, p=0.002); vit-b32-timm q=5 vs svm_rbf_unbal (d=+0.390, p=0.002); vit-b32-timm q=6 vs svm_linear_unbal (d=+0.525, p=0.002); vit-b32-timm q=6 vs svm_rbf_unbal (d=+0.354, p=0.002); vit-b32-timm q=8 vs svm_linear_unbal (d=+0.535, p=0.002); vit-b32-timm q=8 vs svm_rbf_unbal (d=+0.272, p=0.002); vit-b32-timm q=8 vs svm_rbf_bal (d=+0.011, p=0.047); vit-b32-timm q=9 vs svm_linear_unbal (d=+0.537, p=0.002); vit-b32-timm q=9 vs svm_rbf_unbal (d=+0.275, p=0.002); vit-b32-timm q=10 vs svm_linear_unbal (d=+0.538, p=0.002); vit-b32-timm q=10 vs svm_rbf_unbal (d=+0.257, p=0.002); vit-b32-timm q=11 vs svm_linear_unbal (d=+0.531, p=0.002); vit-b32-timm q=11 vs svm_rbf_unbal (d=+0.225, p=0.002); vit-b32-timm q=12 vs svm_linear_unbal (d=+0.533, p=0.002); vit-b32-timm q=12 vs svm_rbf_unbal (d=+0.230, p=0.002); vit-b32-timm q=16 vs svm_linear_unbal (d=+0.531, p=0.002); vit-b32-timm q=16 vs svm_rbf_unbal (d=+0.221, p=0.002)
- cells where qsvm_bal loses to a classical baseline at p < 0.05: 5 of 198

  - vs svm_linear_bal: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 1 / 33 cells (medsiglip-v2 q=16); mean delta over cells -0.0039; paired wins/ties/losses summed 152/3/175
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 33 cells; losses at p<0.05 in 3 / 33 cells (rad-dino q=3, rad-dino q=9, rad-dino q=10); mean delta over cells -0.0031; paired wins/ties/losses summed 141/5/184

### qsvm_bal_b0.25

- cells where qsvm_bal_b0.25 beats a classical baseline at p < 0.05: 70: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.513, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.241, p=0.002); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.513, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.247, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.517, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.250, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.521, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.233, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.524, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.226, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.548, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.219, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.558, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.231, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.325, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.186, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.230, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.180, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.231, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.170, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.207, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.191, p=0.002); rad-dino q=2 vs svm_linear_unbal (d=+0.496, p=0.002); rad-dino q=2 vs svm_rbf_unbal (d=+0.403, p=0.002); rad-dino q=2 vs svm_rbf_bal (d=+0.010, p=0.021); rad-dino q=3 vs svm_linear_unbal (d=+0.500, p=0.002); rad-dino q=3 vs svm_rbf_unbal (d=+0.361, p=0.002); rad-dino q=4 vs svm_linear_unbal (d=+0.518, p=0.002); rad-dino q=4 vs svm_rbf_unbal (d=+0.315, p=0.002); rad-dino q=5 vs svm_linear_unbal (d=+0.521, p=0.002); rad-dino q=5 vs svm_rbf_unbal (d=+0.312, p=0.002); rad-dino q=6 vs svm_linear_unbal (d=+0.533, p=0.002); rad-dino q=6 vs svm_rbf_unbal (d=+0.320, p=0.002); rad-dino q=8 vs svm_linear_unbal (d=+0.551, p=0.002); rad-dino q=8 vs svm_rbf_unbal (d=+0.308, p=0.002); rad-dino q=9 vs svm_linear_unbal (d=+0.549, p=0.002); rad-dino q=9 vs svm_rbf_unbal (d=+0.311, p=0.002); rad-dino q=10 vs svm_linear_unbal (d=+0.555, p=0.002); rad-dino q=10 vs svm_rbf_unbal (d=+0.301, p=0.002); rad-dino q=11 vs svm_linear_unbal (d=+0.555, p=0.002); rad-dino q=11 vs svm_rbf_unbal (d=+0.294, p=0.002); rad-dino q=12 vs svm_linear_unbal (d=+0.554, p=0.002); rad-dino q=12 vs svm_rbf_unbal (d=+0.274, p=0.002); rad-dino q=16 vs svm_linear_unbal (d=+0.489, p=0.002); rad-dino q=16 vs svm_rbf_unbal (d=+0.226, p=0.002); vit-b32-timm q=2 vs svm_linear_unbal (d=+0.490, p=0.002); vit-b32-timm q=2 vs svm_rbf_unbal (d=+0.473, p=0.002); vit-b32-timm q=3 vs svm_linear_unbal (d=+0.497, p=0.002); vit-b32-timm q=3 vs svm_linear_bal (d=+0.005, p=0.029); vit-b32-timm q=3 vs svm_rbf_unbal (d=+0.490, p=0.002); vit-b32-timm q=4 vs svm_linear_unbal (d=+0.505, p=0.002); vit-b32-timm q=4 vs svm_rbf_unbal (d=+0.488, p=0.002); vit-b32-timm q=5 vs svm_linear_unbal (d=+0.532, p=0.002); vit-b32-timm q=5 vs svm_rbf_unbal (d=+0.392, p=0.002); vit-b32-timm q=6 vs svm_linear_unbal (d=+0.531, p=0.002); vit-b32-timm q=6 vs svm_rbf_unbal (d=+0.360, p=0.002); vit-b32-timm q=8 vs svm_linear_unbal (d=+0.534, p=0.002); vit-b32-timm q=8 vs svm_rbf_unbal (d=+0.271, p=0.002); vit-b32-timm q=8 vs svm_rbf_bal (d=+0.010, p=0.035); vit-b32-timm q=9 vs svm_linear_unbal (d=+0.538, p=0.002); vit-b32-timm q=9 vs svm_rbf_unbal (d=+0.277, p=0.002); vit-b32-timm q=10 vs svm_linear_unbal (d=+0.536, p=0.002); vit-b32-timm q=10 vs svm_rbf_unbal (d=+0.254, p=0.002); vit-b32-timm q=11 vs svm_linear_unbal (d=+0.540, p=0.002); vit-b32-timm q=11 vs svm_rbf_unbal (d=+0.234, p=0.002); vit-b32-timm q=12 vs svm_linear_unbal (d=+0.545, p=0.002); vit-b32-timm q=12 vs svm_rbf_unbal (d=+0.241, p=0.002); vit-b32-timm q=12 vs svm_rbf_cv (d=+0.012, p=0.012); vit-b32-timm q=16 vs svm_linear_unbal (d=+0.545, p=0.002); vit-b32-timm q=16 vs svm_rbf_unbal (d=+0.235, p=0.002)
- cells where qsvm_bal_b0.25 loses to a classical baseline at p < 0.05: 3 of 198

  - vs svm_linear_bal: wins at p<0.05 in 1 / 33 cells (vit-b32-timm q=3); losses at p<0.05 in 1 / 33 cells (medsiglip-v2 q=10); mean delta over cells -0.0004; paired wins/ties/losses summed 154/20/156
  - vs svm_rbf_cv: wins at p<0.05 in 1 / 33 cells (vit-b32-timm q=12); losses at p<0.05 in 1 / 33 cells (medsiglip-v2 q=12); mean delta over cells +0.0005; paired wins/ties/losses summed 173/7/150

### qsvm_paper_unbal

- cells where qsvm_paper_unbal beats a classical baseline at p < 0.05: 22: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.354, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.082, p=0.008); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.413, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.147, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.427, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.160, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.441, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.152, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.430, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.132, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.476, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.147, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.475, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.147, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.258, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.119, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.166, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.116, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.170, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.109, p=0.004); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.137, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.121, p=0.002)
- cells where qsvm_paper_unbal loses to a classical baseline at p < 0.05: 44 of 66

  - vs svm_linear_bal: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 11 / 11 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0899; paired wins/ties/losses summed 3/0/107
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 11 / 11 cells (medsiglip-v2 q=2, medsiglip-v2 q=3, medsiglip-v2 q=4, medsiglip-v2 q=5, medsiglip-v2 q=6, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0841; paired wins/ties/losses summed 4/0/106

### qsvm_paper_bal

- cells where qsvm_paper_bal beats a classical baseline at p < 0.05: 22: medsiglip-v2 q=2 vs svm_linear_unbal (d=+0.498, p=0.002); medsiglip-v2 q=2 vs svm_rbf_unbal (d=+0.226, p=0.002); medsiglip-v2 q=3 vs svm_linear_unbal (d=+0.497, p=0.002); medsiglip-v2 q=3 vs svm_rbf_unbal (d=+0.231, p=0.002); medsiglip-v2 q=4 vs svm_linear_unbal (d=+0.501, p=0.002); medsiglip-v2 q=4 vs svm_rbf_unbal (d=+0.234, p=0.002); medsiglip-v2 q=5 vs svm_linear_unbal (d=+0.504, p=0.002); medsiglip-v2 q=5 vs svm_rbf_unbal (d=+0.216, p=0.002); medsiglip-v2 q=6 vs svm_linear_unbal (d=+0.509, p=0.002); medsiglip-v2 q=6 vs svm_rbf_unbal (d=+0.211, p=0.002); medsiglip-v2 q=8 vs svm_linear_unbal (d=+0.519, p=0.002); medsiglip-v2 q=8 vs svm_rbf_unbal (d=+0.190, p=0.002); medsiglip-v2 q=9 vs svm_linear_unbal (d=+0.521, p=0.002); medsiglip-v2 q=9 vs svm_rbf_unbal (d=+0.193, p=0.002); medsiglip-v2 q=10 vs svm_linear_unbal (d=+0.282, p=0.002); medsiglip-v2 q=10 vs svm_rbf_unbal (d=+0.143, p=0.002); medsiglip-v2 q=11 vs svm_linear_unbal (d=+0.196, p=0.002); medsiglip-v2 q=11 vs svm_rbf_unbal (d=+0.146, p=0.002); medsiglip-v2 q=12 vs svm_linear_unbal (d=+0.197, p=0.002); medsiglip-v2 q=12 vs svm_rbf_unbal (d=+0.137, p=0.002); medsiglip-v2 q=16 vs svm_linear_unbal (d=+0.173, p=0.002); medsiglip-v2 q=16 vs svm_rbf_unbal (d=+0.157, p=0.002)
- cells where qsvm_paper_bal loses to a classical baseline at p < 0.05: 24 of 66

  - vs svm_linear_bal: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 7 / 11 cells (medsiglip-v2 q=3, medsiglip-v2 q=8, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0308; paired wins/ties/losses summed 16/1/93
  - vs svm_rbf_cv: wins at p<0.05 in 0 / 11 cells; losses at p<0.05 in 6 / 11 cells (medsiglip-v2 q=5, medsiglip-v2 q=9, medsiglip-v2 q=10, medsiglip-v2 q=11, medsiglip-v2 q=12, medsiglip-v2 q=16); mean delta over cells -0.0250; paired wins/ties/losses summed 26/0/84

## medsiglip-v2: stored pipeline (train / trace, test raw) next to the corrected raw kernels

| q | paper unbal | raw unbal | paper bal | raw bal |
|---|---|---|---|---|
| 2 | 0.354 (tr 0.00, col 0.0) | 0.000 (tr 0.00, col 1.0) | 0.498 (tr 0.28, col 0.0) | 0.509 (tr 0.50, col 0.0) |
| 3 | 0.413 (tr 0.00, col 0.0) | 0.000 (tr 0.00, col 1.0) | 0.497 (tr 0.28, col 0.0) | 0.514 (tr 0.51, col 0.0) |
| 4 | 0.427 (tr 0.00, col 0.0) | 0.130 (tr 0.13, col 0.2) | 0.501 (tr 0.28, col 0.0) | 0.514 (tr 0.51, col 0.0) |
| 5 | 0.441 (tr 0.00, col 0.0) | 0.232 (tr 0.22, col 0.0) | 0.504 (tr 0.28, col 0.0) | 0.525 (tr 0.54, col 0.0) |
| 6 | 0.430 (tr 0.00, col 0.0) | 0.242 (tr 0.25, col 0.0) | 0.509 (tr 0.28, col 0.0) | 0.529 (tr 0.55, col 0.0) |
| 8 | 0.476 (tr 0.00, col 0.0) | 0.324 (tr 0.35, col 0.0) | 0.519 (tr 0.28, col 0.0) | 0.541 (tr 0.59, col 0.0) |
| 9 | 0.475 (tr 0.00, col 0.0) | 0.326 (tr 0.36, col 0.0) | 0.521 (tr 0.28, col 0.0) | 0.549 (tr 0.60, col 0.0) |
| 10 | 0.508 (tr 0.00, col 0.0) | 0.379 (tr 0.42, col 0.0) | 0.532 (tr 0.28, col 0.0) | 0.568 (tr 0.63, col 0.0) |
| 11 | 0.508 (tr 0.00, col 0.0) | 0.398 (tr 0.46, col 0.0) | 0.538 (tr 0.28, col 0.0) | 0.568 (tr 0.64, col 0.0) |
| 12 | 0.511 (tr 0.00, col 0.0) | 0.405 (tr 0.49, col 0.0) | 0.538 (tr 0.28, col 0.0) | 0.570 (tr 0.66, col 0.0) |
| 16 | 0.503 (tr 0.00, col 0.0) | 0.402 (tr 0.58, col 0.0) | 0.539 (tr 0.28, col 0.0) | 0.559 (tr 0.72, col 0.0) |

