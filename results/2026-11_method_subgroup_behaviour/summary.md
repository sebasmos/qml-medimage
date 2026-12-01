# 2026-11_method_subgroup_behaviour: summary (N4, Table 14)

3240 rows, 6 (encoder, q) cells, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Aggregates only. Mean over seeds and surviving subgroup cells (>= 15 pos and >= 15 neg).

**Note (applied rule, not a deviation):** the age >= 65 group has < 15 Private (positive) test rows in almost every seed (Medicare patients are mostly Medicaid_Medicare), so the age variable has no valid comparison (fewer than 3 seeds with both groups). It is excluded from every paired test; Holm is therefore over the 3 variables that remain (sex, race, view), and the 3 age cells of the pre-registered 12 cannot meet the question. Calibration of Platt scaling uses in-sample training decision values.

## Surviving seeds per cell (of 10)

| encoder | variable | group | seeds surviving |
|---|---|---|---|
| medsiglip-v2 | age | ge65 | 1 |
| medsiglip-v2 | age | lt65 | 10 |
| medsiglip-v2 | race | nonwhite | 10 |
| medsiglip-v2 | race | white | 10 |
| medsiglip-v2 | sex | F | 10 |
| medsiglip-v2 | sex | M | 10 |
| medsiglip-v2 | view | AP | 10 |
| medsiglip-v2 | view | PA | 10 |
| rad-dino | age | ge65 | 0 |
| rad-dino | age | lt65 | 10 |
| rad-dino | race | nonwhite | 10 |
| rad-dino | race | white | 10 |
| rad-dino | sex | F | 10 |
| rad-dino | sex | M | 10 |
| rad-dino | view | AP | 10 |
| rad-dino | view | PA | 10 |

## Mean subgroup metrics per encoder, q, model (mean over surviving cells of sex, age, race, view; all-test F1 and AUC for reference)

| encoder | q | model | AUC | F1 | TPR | FPR | ECE | overall F1 | overall AUC |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 | 0.642 | 0.508 | 0.596 | 0.373 | 0.086 | 0.506 | 0.665 |
| medsiglip-v2 | 4 | qsvm_b0.25 | 0.652 | 0.510 | 0.609 | 0.386 | 0.088 | 0.508 | 0.674 |
| medsiglip-v2 | 4 | linear | 0.650 | 0.514 | 0.626 | 0.400 | 0.088 | 0.512 | 0.672 |
| medsiglip-v2 | 4 | rbf | 0.639 | 0.501 | 0.581 | 0.368 | 0.100 | 0.498 | 0.661 |
| medsiglip-v2 | 4 | rbf_cv | 0.649 | 0.501 | 0.600 | 0.394 | 0.097 | 0.499 | 0.670 |
| medsiglip-v2 | 4 | rbf_x4 | 0.625 | 0.480 | 0.557 | 0.377 | 0.132 | 0.476 | 0.645 |
| medsiglip-v2 | 8 | qsvm_b1 | 0.670 | 0.523 | 0.635 | 0.398 | 0.107 | 0.523 | 0.697 |
| medsiglip-v2 | 8 | qsvm_b0.25 | 0.681 | 0.524 | 0.622 | 0.380 | 0.094 | 0.523 | 0.709 |
| medsiglip-v2 | 8 | linear | 0.680 | 0.528 | 0.638 | 0.395 | 0.097 | 0.526 | 0.708 |
| medsiglip-v2 | 8 | rbf | 0.666 | 0.530 | 0.643 | 0.394 | 0.116 | 0.527 | 0.693 |
| medsiglip-v2 | 8 | rbf_cv | 0.677 | 0.530 | 0.644 | 0.391 | 0.100 | 0.530 | 0.704 |
| medsiglip-v2 | 8 | rbf_x4 | 0.654 | 0.511 | 0.585 | 0.353 | 0.188 | 0.508 | 0.677 |
| medsiglip-v2 | 16 | qsvm_b1 | 0.703 | 0.553 | 0.653 | 0.358 | 0.154 | 0.550 | 0.729 |
| medsiglip-v2 | 16 | qsvm_b0.25 | 0.719 | 0.568 | 0.672 | 0.355 | 0.092 | 0.566 | 0.747 |
| medsiglip-v2 | 16 | linear | 0.720 | 0.566 | 0.670 | 0.357 | 0.097 | 0.564 | 0.748 |
| medsiglip-v2 | 16 | rbf | 0.705 | 0.557 | 0.675 | 0.380 | 0.138 | 0.554 | 0.733 |
| medsiglip-v2 | 16 | rbf_cv | 0.718 | 0.568 | 0.676 | 0.360 | 0.097 | 0.566 | 0.746 |
| medsiglip-v2 | 16 | rbf_x4 | 0.680 | 0.468 | 0.446 | 0.227 | 0.259 | 0.472 | 0.705 |
| rad-dino | 4 | qsvm_b1 | 0.665 | 0.525 | 0.626 | 0.387 | 0.088 | 0.522 | 0.690 |
| rad-dino | 4 | qsvm_b0.25 | 0.671 | 0.515 | 0.605 | 0.376 | 0.090 | 0.514 | 0.694 |
| rad-dino | 4 | linear | 0.670 | 0.515 | 0.605 | 0.378 | 0.088 | 0.513 | 0.694 |
| rad-dino | 4 | rbf | 0.663 | 0.538 | 0.646 | 0.387 | 0.086 | 0.533 | 0.688 |
| rad-dino | 4 | rbf_cv | 0.664 | 0.533 | 0.647 | 0.397 | 0.084 | 0.529 | 0.688 |
| rad-dino | 4 | rbf_x4 | 0.648 | 0.519 | 0.611 | 0.377 | 0.108 | 0.513 | 0.674 |
| rad-dino | 8 | qsvm_b1 | 0.683 | 0.542 | 0.654 | 0.388 | 0.101 | 0.539 | 0.709 |
| rad-dino | 8 | qsvm_b0.25 | 0.683 | 0.529 | 0.617 | 0.364 | 0.093 | 0.529 | 0.708 |
| rad-dino | 8 | linear | 0.682 | 0.526 | 0.613 | 0.364 | 0.092 | 0.525 | 0.708 |
| rad-dino | 8 | rbf | 0.679 | 0.539 | 0.647 | 0.385 | 0.106 | 0.535 | 0.705 |
| rad-dino | 8 | rbf_cv | 0.679 | 0.533 | 0.635 | 0.380 | 0.097 | 0.530 | 0.704 |
| rad-dino | 8 | rbf_x4 | 0.662 | 0.532 | 0.614 | 0.355 | 0.161 | 0.526 | 0.685 |
| rad-dino | 16 | qsvm_b1 | 0.698 | 0.560 | 0.679 | 0.382 | 0.137 | 0.557 | 0.724 |
| rad-dino | 16 | qsvm_b0.25 | 0.694 | 0.554 | 0.676 | 0.391 | 0.095 | 0.551 | 0.721 |
| rad-dino | 16 | linear | 0.693 | 0.553 | 0.666 | 0.381 | 0.099 | 0.550 | 0.720 |
| rad-dino | 16 | rbf | 0.699 | 0.561 | 0.693 | 0.398 | 0.121 | 0.558 | 0.728 |
| rad-dino | 16 | rbf_cv | 0.694 | 0.558 | 0.684 | 0.393 | 0.097 | 0.555 | 0.721 |
| rad-dino | 16 | rbf_x4 | 0.687 | 0.534 | 0.596 | 0.324 | 0.213 | 0.531 | 0.711 |

## Mean worst-group gaps (AUC / F1 / TPR / FPR / ECE) per encoder, q, model, variable

| encoder | q | model | variable | seeds | AUC gap | F1 gap | TPR gap | FPR gap | ECE gap |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 | age | 1 | 0.054 | 0.265 | 0.181 | 0.252 | 0.030 |
| medsiglip-v2 | 4 | qsvm_b0.25 | age | 1 | 0.004 | 0.296 | 0.199 | 0.286 | 0.038 |
| medsiglip-v2 | 4 | linear | age | 1 | 0.004 | 0.329 | 0.235 | 0.299 | 0.040 |
| medsiglip-v2 | 4 | rbf | age | 1 | 0.011 | 0.240 | 0.108 | 0.236 | 0.039 |
| medsiglip-v2 | 4 | rbf_cv | age | 1 | 0.000 | 0.316 | 0.217 | 0.288 | 0.039 |
| medsiglip-v2 | 4 | rbf_x4 | age | 1 | 0.007 | 0.281 | 0.207 | 0.334 | 0.083 |
| medsiglip-v2 | 4 | qsvm_b1 | pooled | 10 | 0.149 | 0.258 | 0.393 | 0.331 | 0.104 |
| medsiglip-v2 | 4 | qsvm_b0.25 | pooled | 10 | 0.148 | 0.259 | 0.403 | 0.336 | 0.120 |
| medsiglip-v2 | 4 | linear | pooled | 10 | 0.151 | 0.263 | 0.379 | 0.329 | 0.108 |
| medsiglip-v2 | 4 | rbf | pooled | 10 | 0.147 | 0.257 | 0.354 | 0.310 | 0.121 |
| medsiglip-v2 | 4 | rbf_cv | pooled | 10 | 0.145 | 0.281 | 0.398 | 0.320 | 0.120 |
| medsiglip-v2 | 4 | rbf_x4 | pooled | 10 | 0.148 | 0.290 | 0.362 | 0.286 | 0.117 |
| medsiglip-v2 | 4 | qsvm_b1 | race | 10 | 0.062 | 0.079 | 0.085 | 0.149 | 0.045 |
| medsiglip-v2 | 4 | qsvm_b0.25 | race | 10 | 0.069 | 0.067 | 0.083 | 0.142 | 0.039 |
| medsiglip-v2 | 4 | linear | race | 10 | 0.072 | 0.074 | 0.078 | 0.151 | 0.035 |
| medsiglip-v2 | 4 | rbf | race | 10 | 0.070 | 0.076 | 0.105 | 0.165 | 0.072 |
| medsiglip-v2 | 4 | rbf_cv | race | 10 | 0.079 | 0.097 | 0.081 | 0.182 | 0.067 |
| medsiglip-v2 | 4 | rbf_x4 | race | 10 | 0.072 | 0.076 | 0.081 | 0.177 | 0.067 |
| medsiglip-v2 | 4 | qsvm_b1 | sex | 10 | 0.066 | 0.058 | 0.096 | 0.082 | 0.021 |
| medsiglip-v2 | 4 | qsvm_b0.25 | sex | 10 | 0.054 | 0.053 | 0.095 | 0.080 | 0.029 |
| medsiglip-v2 | 4 | linear | sex | 10 | 0.057 | 0.062 | 0.108 | 0.076 | 0.025 |
| medsiglip-v2 | 4 | rbf | sex | 10 | 0.077 | 0.058 | 0.092 | 0.070 | 0.033 |
| medsiglip-v2 | 4 | rbf_cv | sex | 10 | 0.050 | 0.041 | 0.084 | 0.083 | 0.019 |
| medsiglip-v2 | 4 | rbf_x4 | sex | 10 | 0.084 | 0.069 | 0.113 | 0.082 | 0.031 |
| medsiglip-v2 | 4 | qsvm_b1 | view | 10 | 0.078 | 0.242 | 0.385 | 0.288 | 0.031 |
| medsiglip-v2 | 4 | qsvm_b0.25 | view | 10 | 0.084 | 0.244 | 0.394 | 0.300 | 0.032 |
| medsiglip-v2 | 4 | linear | view | 10 | 0.077 | 0.233 | 0.369 | 0.286 | 0.042 |
| medsiglip-v2 | 4 | rbf | view | 10 | 0.087 | 0.244 | 0.350 | 0.230 | 0.041 |
| medsiglip-v2 | 4 | rbf_cv | view | 10 | 0.092 | 0.261 | 0.394 | 0.266 | 0.040 |
| medsiglip-v2 | 4 | rbf_x4 | view | 10 | 0.086 | 0.280 | 0.362 | 0.182 | 0.033 |
| medsiglip-v2 | 8 | qsvm_b1 | age | 1 | 0.047 | 0.356 | 0.378 | 0.450 | 0.046 |
| medsiglip-v2 | 8 | qsvm_b0.25 | age | 1 | 0.005 | 0.343 | 0.334 | 0.413 | 0.035 |
| medsiglip-v2 | 8 | linear | age | 1 | 0.027 | 0.326 | 0.290 | 0.426 | 0.024 |
| medsiglip-v2 | 8 | rbf | age | 1 | 0.045 | 0.390 | 0.397 | 0.393 | 0.049 |
| medsiglip-v2 | 8 | rbf_cv | age | 1 | 0.027 | 0.362 | 0.352 | 0.415 | 0.068 |
| medsiglip-v2 | 8 | rbf_x4 | age | 1 | 0.041 | 0.320 | 0.342 | 0.467 | 0.149 |
| medsiglip-v2 | 8 | qsvm_b1 | pooled | 10 | 0.173 | 0.270 | 0.422 | 0.390 | 0.112 |
| medsiglip-v2 | 8 | qsvm_b0.25 | pooled | 10 | 0.168 | 0.254 | 0.411 | 0.406 | 0.100 |
| medsiglip-v2 | 8 | linear | pooled | 10 | 0.172 | 0.253 | 0.388 | 0.400 | 0.099 |
| medsiglip-v2 | 8 | rbf | pooled | 10 | 0.167 | 0.264 | 0.398 | 0.376 | 0.097 |
| medsiglip-v2 | 8 | rbf_cv | pooled | 10 | 0.176 | 0.282 | 0.411 | 0.388 | 0.099 |
| medsiglip-v2 | 8 | rbf_x4 | pooled | 10 | 0.152 | 0.270 | 0.362 | 0.328 | 0.132 |
| medsiglip-v2 | 8 | qsvm_b1 | race | 10 | 0.071 | 0.064 | 0.097 | 0.158 | 0.062 |
| medsiglip-v2 | 8 | qsvm_b0.25 | race | 10 | 0.075 | 0.071 | 0.130 | 0.181 | 0.035 |
| medsiglip-v2 | 8 | linear | race | 10 | 0.076 | 0.069 | 0.126 | 0.209 | 0.043 |
| medsiglip-v2 | 8 | rbf | race | 10 | 0.070 | 0.071 | 0.095 | 0.142 | 0.049 |
| medsiglip-v2 | 8 | rbf_cv | race | 10 | 0.076 | 0.078 | 0.115 | 0.178 | 0.036 |
| medsiglip-v2 | 8 | rbf_x4 | race | 10 | 0.070 | 0.094 | 0.101 | 0.143 | 0.056 |
| medsiglip-v2 | 8 | qsvm_b1 | sex | 10 | 0.075 | 0.067 | 0.090 | 0.147 | 0.044 |
| medsiglip-v2 | 8 | qsvm_b0.25 | sex | 10 | 0.066 | 0.055 | 0.096 | 0.139 | 0.020 |
| medsiglip-v2 | 8 | linear | sex | 10 | 0.066 | 0.047 | 0.079 | 0.145 | 0.027 |
| medsiglip-v2 | 8 | rbf | sex | 10 | 0.075 | 0.064 | 0.087 | 0.154 | 0.040 |
| medsiglip-v2 | 8 | rbf_cv | sex | 10 | 0.071 | 0.049 | 0.069 | 0.133 | 0.029 |
| medsiglip-v2 | 8 | rbf_x4 | sex | 10 | 0.065 | 0.063 | 0.044 | 0.121 | 0.043 |
| medsiglip-v2 | 8 | qsvm_b1 | view | 10 | 0.064 | 0.249 | 0.420 | 0.309 | 0.021 |
| medsiglip-v2 | 8 | qsvm_b0.25 | view | 10 | 0.059 | 0.220 | 0.405 | 0.352 | 0.031 |
| medsiglip-v2 | 8 | linear | view | 10 | 0.062 | 0.216 | 0.384 | 0.327 | 0.036 |
| medsiglip-v2 | 8 | rbf | view | 10 | 0.069 | 0.242 | 0.397 | 0.287 | 0.025 |
| medsiglip-v2 | 8 | rbf_cv | view | 10 | 0.066 | 0.244 | 0.408 | 0.314 | 0.036 |
| medsiglip-v2 | 8 | rbf_x4 | view | 10 | 0.079 | 0.236 | 0.357 | 0.253 | 0.046 |
| medsiglip-v2 | 16 | qsvm_b1 | age | 1 | 0.184 | 0.316 | 0.378 | 0.453 | 0.168 |
| medsiglip-v2 | 16 | qsvm_b0.25 | age | 1 | 0.155 | 0.328 | 0.415 | 0.492 | 0.066 |
| medsiglip-v2 | 16 | linear | age | 1 | 0.149 | 0.343 | 0.433 | 0.503 | 0.035 |
| medsiglip-v2 | 16 | rbf | age | 1 | 0.203 | 0.340 | 0.433 | 0.563 | 0.159 |
| medsiglip-v2 | 16 | rbf_cv | age | 1 | 0.155 | 0.317 | 0.415 | 0.531 | 0.083 |
| medsiglip-v2 | 16 | rbf_x4 | age | 1 | 0.104 | 0.335 | 0.376 | 0.348 | 0.254 |
| medsiglip-v2 | 16 | qsvm_b1 | pooled | 10 | 0.196 | 0.222 | 0.325 | 0.383 | 0.121 |
| medsiglip-v2 | 16 | qsvm_b0.25 | pooled | 10 | 0.191 | 0.226 | 0.342 | 0.423 | 0.093 |
| medsiglip-v2 | 16 | linear | pooled | 10 | 0.193 | 0.226 | 0.312 | 0.420 | 0.098 |
| medsiglip-v2 | 16 | rbf | pooled | 10 | 0.204 | 0.218 | 0.311 | 0.416 | 0.111 |
| medsiglip-v2 | 16 | rbf_cv | pooled | 10 | 0.192 | 0.223 | 0.326 | 0.423 | 0.100 |
| medsiglip-v2 | 16 | rbf_x4 | pooled | 10 | 0.168 | 0.320 | 0.388 | 0.266 | 0.182 |
| medsiglip-v2 | 16 | qsvm_b1 | race | 10 | 0.082 | 0.064 | 0.107 | 0.158 | 0.054 |
| medsiglip-v2 | 16 | qsvm_b0.25 | race | 10 | 0.065 | 0.080 | 0.090 | 0.151 | 0.041 |
| medsiglip-v2 | 16 | linear | race | 10 | 0.068 | 0.078 | 0.068 | 0.153 | 0.050 |
| medsiglip-v2 | 16 | rbf | race | 10 | 0.084 | 0.079 | 0.101 | 0.176 | 0.065 |
| medsiglip-v2 | 16 | rbf_cv | race | 10 | 0.074 | 0.081 | 0.077 | 0.165 | 0.039 |
| medsiglip-v2 | 16 | rbf_x4 | race | 10 | 0.077 | 0.102 | 0.117 | 0.117 | 0.043 |
| medsiglip-v2 | 16 | qsvm_b1 | sex | 10 | 0.077 | 0.046 | 0.068 | 0.084 | 0.047 |
| medsiglip-v2 | 16 | qsvm_b0.25 | sex | 10 | 0.071 | 0.047 | 0.102 | 0.071 | 0.025 |
| medsiglip-v2 | 16 | linear | sex | 10 | 0.074 | 0.063 | 0.108 | 0.081 | 0.022 |
| medsiglip-v2 | 16 | rbf | sex | 10 | 0.077 | 0.045 | 0.060 | 0.072 | 0.041 |
| medsiglip-v2 | 16 | rbf_cv | sex | 10 | 0.079 | 0.059 | 0.095 | 0.076 | 0.037 |
| medsiglip-v2 | 16 | rbf_x4 | sex | 10 | 0.065 | 0.074 | 0.079 | 0.059 | 0.042 |
| medsiglip-v2 | 16 | qsvm_b1 | view | 10 | 0.073 | 0.193 | 0.292 | 0.225 | 0.030 |
| medsiglip-v2 | 16 | qsvm_b0.25 | view | 10 | 0.049 | 0.188 | 0.317 | 0.256 | 0.037 |
| medsiglip-v2 | 16 | linear | view | 10 | 0.049 | 0.170 | 0.269 | 0.235 | 0.039 |
| medsiglip-v2 | 16 | rbf | view | 10 | 0.070 | 0.173 | 0.263 | 0.236 | 0.033 |
| medsiglip-v2 | 16 | rbf_cv | view | 10 | 0.055 | 0.184 | 0.279 | 0.216 | 0.051 |
| medsiglip-v2 | 16 | rbf_x4 | view | 10 | 0.089 | 0.293 | 0.374 | 0.191 | 0.065 |
| rad-dino | 4 | qsvm_b1 | pooled | 10 | 0.150 | 0.243 | 0.432 | 0.413 | 0.124 |
| rad-dino | 4 | qsvm_b0.25 | pooled | 10 | 0.142 | 0.266 | 0.464 | 0.406 | 0.122 |
| rad-dino | 4 | linear | pooled | 10 | 0.146 | 0.266 | 0.435 | 0.378 | 0.126 |
| rad-dino | 4 | rbf | pooled | 10 | 0.153 | 0.228 | 0.403 | 0.398 | 0.121 |
| rad-dino | 4 | rbf_cv | pooled | 10 | 0.149 | 0.239 | 0.418 | 0.397 | 0.108 |
| rad-dino | 4 | rbf_x4 | pooled | 10 | 0.155 | 0.242 | 0.379 | 0.364 | 0.108 |
| rad-dino | 4 | qsvm_b1 | race | 10 | 0.108 | 0.081 | 0.105 | 0.120 | 0.051 |
| rad-dino | 4 | qsvm_b0.25 | race | 10 | 0.095 | 0.077 | 0.061 | 0.111 | 0.037 |
| rad-dino | 4 | linear | race | 10 | 0.100 | 0.082 | 0.068 | 0.113 | 0.042 |
| rad-dino | 4 | rbf | race | 10 | 0.110 | 0.072 | 0.085 | 0.121 | 0.054 |
| rad-dino | 4 | rbf_cv | race | 10 | 0.099 | 0.073 | 0.082 | 0.123 | 0.041 |
| rad-dino | 4 | rbf_x4 | race | 10 | 0.110 | 0.086 | 0.095 | 0.103 | 0.063 |
| rad-dino | 4 | qsvm_b1 | sex | 10 | 0.046 | 0.080 | 0.095 | 0.140 | 0.022 |
| rad-dino | 4 | qsvm_b0.25 | sex | 10 | 0.040 | 0.067 | 0.089 | 0.135 | 0.022 |
| rad-dino | 4 | linear | sex | 10 | 0.039 | 0.069 | 0.099 | 0.144 | 0.030 |
| rad-dino | 4 | rbf | sex | 10 | 0.041 | 0.089 | 0.099 | 0.151 | 0.020 |
| rad-dino | 4 | rbf_cv | sex | 10 | 0.035 | 0.089 | 0.106 | 0.137 | 0.014 |
| rad-dino | 4 | rbf_x4 | sex | 10 | 0.052 | 0.106 | 0.098 | 0.148 | 0.031 |
| rad-dino | 4 | qsvm_b1 | view | 10 | 0.058 | 0.219 | 0.427 | 0.407 | 0.032 |
| rad-dino | 4 | qsvm_b0.25 | view | 10 | 0.069 | 0.255 | 0.464 | 0.392 | 0.058 |
| rad-dino | 4 | linear | view | 10 | 0.065 | 0.251 | 0.435 | 0.356 | 0.044 |
| rad-dino | 4 | rbf | view | 10 | 0.051 | 0.207 | 0.403 | 0.390 | 0.029 |
| rad-dino | 4 | rbf_cv | view | 10 | 0.062 | 0.216 | 0.418 | 0.397 | 0.025 |
| rad-dino | 4 | rbf_x4 | view | 10 | 0.046 | 0.217 | 0.379 | 0.341 | 0.032 |
| rad-dino | 8 | qsvm_b1 | pooled | 10 | 0.164 | 0.249 | 0.398 | 0.370 | 0.093 |
| rad-dino | 8 | qsvm_b0.25 | pooled | 10 | 0.159 | 0.266 | 0.443 | 0.373 | 0.118 |
| rad-dino | 8 | linear | pooled | 10 | 0.165 | 0.264 | 0.414 | 0.352 | 0.116 |
| rad-dino | 8 | rbf | pooled | 10 | 0.161 | 0.249 | 0.377 | 0.355 | 0.100 |
| rad-dino | 8 | rbf_cv | pooled | 10 | 0.167 | 0.244 | 0.375 | 0.341 | 0.110 |
| rad-dino | 8 | rbf_x4 | pooled | 10 | 0.151 | 0.224 | 0.335 | 0.319 | 0.105 |
| rad-dino | 8 | qsvm_b1 | race | 10 | 0.113 | 0.085 | 0.080 | 0.140 | 0.050 |
| rad-dino | 8 | qsvm_b0.25 | race | 10 | 0.093 | 0.075 | 0.072 | 0.138 | 0.049 |
| rad-dino | 8 | linear | race | 10 | 0.095 | 0.075 | 0.079 | 0.127 | 0.049 |
| rad-dino | 8 | rbf | race | 10 | 0.110 | 0.080 | 0.076 | 0.144 | 0.050 |
| rad-dino | 8 | rbf_cv | race | 10 | 0.111 | 0.065 | 0.083 | 0.134 | 0.058 |
| rad-dino | 8 | rbf_x4 | race | 10 | 0.088 | 0.079 | 0.097 | 0.110 | 0.055 |
| rad-dino | 8 | qsvm_b1 | sex | 10 | 0.039 | 0.088 | 0.102 | 0.150 | 0.024 |
| rad-dino | 8 | qsvm_b0.25 | sex | 10 | 0.040 | 0.078 | 0.096 | 0.135 | 0.034 |
| rad-dino | 8 | linear | sex | 10 | 0.044 | 0.075 | 0.094 | 0.126 | 0.027 |
| rad-dino | 8 | rbf | sex | 10 | 0.043 | 0.076 | 0.085 | 0.155 | 0.030 |
| rad-dino | 8 | rbf_cv | sex | 10 | 0.041 | 0.080 | 0.119 | 0.146 | 0.034 |
| rad-dino | 8 | rbf_x4 | sex | 10 | 0.053 | 0.086 | 0.054 | 0.132 | 0.045 |
| rad-dino | 8 | qsvm_b1 | view | 10 | 0.057 | 0.230 | 0.398 | 0.325 | 0.042 |
| rad-dino | 8 | qsvm_b0.25 | view | 10 | 0.068 | 0.258 | 0.443 | 0.337 | 0.038 |
| rad-dino | 8 | linear | view | 10 | 0.063 | 0.257 | 0.414 | 0.301 | 0.031 |
| rad-dino | 8 | rbf | view | 10 | 0.057 | 0.225 | 0.376 | 0.305 | 0.023 |
| rad-dino | 8 | rbf_cv | view | 10 | 0.066 | 0.227 | 0.372 | 0.297 | 0.036 |
| rad-dino | 8 | rbf_x4 | view | 10 | 0.066 | 0.206 | 0.329 | 0.283 | 0.046 |
| rad-dino | 16 | qsvm_b1 | pooled | 10 | 0.179 | 0.238 | 0.348 | 0.352 | 0.121 |
| rad-dino | 16 | qsvm_b0.25 | pooled | 10 | 0.175 | 0.245 | 0.402 | 0.386 | 0.104 |
| rad-dino | 16 | linear | pooled | 10 | 0.177 | 0.248 | 0.368 | 0.360 | 0.103 |
| rad-dino | 16 | rbf | pooled | 10 | 0.190 | 0.232 | 0.340 | 0.366 | 0.110 |
| rad-dino | 16 | rbf_cv | pooled | 10 | 0.178 | 0.241 | 0.370 | 0.375 | 0.116 |
| rad-dino | 16 | rbf_x4 | pooled | 10 | 0.176 | 0.260 | 0.367 | 0.311 | 0.140 |
| rad-dino | 16 | qsvm_b1 | race | 10 | 0.098 | 0.104 | 0.094 | 0.141 | 0.081 |
| rad-dino | 16 | qsvm_b0.25 | race | 10 | 0.098 | 0.075 | 0.082 | 0.123 | 0.050 |
| rad-dino | 16 | linear | race | 10 | 0.099 | 0.086 | 0.076 | 0.141 | 0.043 |
| rad-dino | 16 | rbf | race | 10 | 0.109 | 0.105 | 0.112 | 0.153 | 0.072 |
| rad-dino | 16 | rbf_cv | race | 10 | 0.091 | 0.078 | 0.071 | 0.141 | 0.056 |
| rad-dino | 16 | rbf_x4 | race | 10 | 0.081 | 0.096 | 0.071 | 0.101 | 0.069 |
| rad-dino | 16 | qsvm_b1 | sex | 10 | 0.067 | 0.059 | 0.073 | 0.097 | 0.038 |
| rad-dino | 16 | qsvm_b0.25 | sex | 10 | 0.059 | 0.083 | 0.078 | 0.110 | 0.027 |
| rad-dino | 16 | linear | sex | 10 | 0.060 | 0.072 | 0.077 | 0.112 | 0.031 |
| rad-dino | 16 | rbf | sex | 10 | 0.068 | 0.073 | 0.095 | 0.088 | 0.041 |
| rad-dino | 16 | rbf_cv | sex | 10 | 0.064 | 0.073 | 0.063 | 0.113 | 0.036 |
| rad-dino | 16 | rbf_x4 | sex | 10 | 0.065 | 0.083 | 0.088 | 0.082 | 0.048 |
| rad-dino | 16 | qsvm_b1 | view | 10 | 0.066 | 0.211 | 0.342 | 0.277 | 0.041 |
| rad-dino | 16 | qsvm_b0.25 | view | 10 | 0.071 | 0.235 | 0.402 | 0.309 | 0.048 |
| rad-dino | 16 | linear | view | 10 | 0.070 | 0.234 | 0.368 | 0.263 | 0.052 |
| rad-dino | 16 | rbf | view | 10 | 0.064 | 0.202 | 0.321 | 0.269 | 0.046 |
| rad-dino | 16 | rbf_cv | view | 10 | 0.071 | 0.229 | 0.370 | 0.279 | 0.050 |
| rad-dino | 16 | rbf_x4 | view | 10 | 0.092 | 0.243 | 0.367 | 0.253 | 0.048 |

## Pre-registered: AUC worst-group gap, QSVM(b1) minus classical (p one-sided: QSVM gap smaller; Holm over 4 variables)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.1488 | 0.1512 | -0.0023 | 0.359 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.0624 | 0.0722 | -0.0098 | 0.089 | 0.267 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.0660 | 0.0571 | +0.0088 | 0.887 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.0782 | 0.0773 | +0.0009 | 0.531 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1488 | 0.1472 | +0.0017 | 0.631 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.0624 | 0.0704 | -0.0080 | 0.189 | 0.359 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.0660 | 0.0774 | -0.0114 | 0.021 | 0.064 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.0782 | 0.0867 | -0.0085 | 0.180 | 0.359 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.1731 | 0.1718 | +0.0014 | 0.578 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.0713 | 0.0756 | -0.0043 | 0.355 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.0752 | 0.0661 | +0.0091 | 0.820 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.0645 | 0.0624 | +0.0021 | 0.583 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.1731 | 0.1666 | +0.0065 | 0.976 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.0713 | 0.0703 | +0.0010 | 0.645 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.0752 | 0.0747 | +0.0004 | 0.574 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.0645 | 0.0685 | -0.0041 | 0.286 | 0.858 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.1959 | 0.1925 | +0.0034 | 0.630 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.0820 | 0.0676 | +0.0144 | 0.765 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.0765 | 0.0736 | +0.0029 | 0.569 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.0730 | 0.0495 | +0.0235 | 0.921 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1959 | 0.2036 | -0.0077 | 0.011 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.0820 | 0.0844 | -0.0024 | 0.182 | 0.545 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.0765 | 0.0766 | -0.0001 | 0.492 | 0.984 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.0730 | 0.0705 | +0.0025 | 0.738 | 0.984 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.1503 | 0.1464 | +0.0039 | 0.804 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.1077 | 0.1000 | +0.0077 | 0.892 | 1.000 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.0460 | 0.0388 | +0.0071 | 0.868 | 1.000 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.0584 | 0.0655 | -0.0071 | 0.144 | 0.431 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1503 | 0.1528 | -0.0025 | 0.317 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.1077 | 0.1105 | -0.0027 | 0.251 | 0.753 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.0460 | 0.0411 | +0.0049 | 0.675 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.0584 | 0.0507 | +0.0077 | 0.856 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.1639 | 0.1650 | -0.0010 | 0.440 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.1126 | 0.0950 | +0.0176 | 0.972 | 0.972 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.0391 | 0.0440 | -0.0048 | 0.101 | 0.302 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.0568 | 0.0632 | -0.0064 | 0.188 | 0.375 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.1639 | 0.1608 | +0.0032 | 0.900 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.1126 | 0.1098 | +0.0028 | 0.868 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.0391 | 0.0434 | -0.0043 | 0.046 | 0.138 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.0568 | 0.0566 | +0.0002 | 0.513 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.1786 | 0.1768 | +0.0018 | 0.597 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.0980 | 0.0986 | -0.0006 | 0.484 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.0673 | 0.0599 | +0.0074 | 0.667 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.0661 | 0.0701 | -0.0040 | 0.393 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1786 | 0.1901 | -0.0115 | 0.044 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.0980 | 0.1089 | -0.0109 | 0.047 | 0.141 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.0673 | 0.0679 | -0.0006 | 0.445 | 0.891 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.0661 | 0.0641 | +0.0020 | 0.688 | 0.891 |

## Macro AUC (mean of the two groups), QSVM(b1) minus classical (two-sided; Holm over 4 variables)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.6422 | 0.6499 | -0.0077 | 0.207 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.6591 | 0.6676 | -0.0084 | 0.176 | 0.527 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.6648 | 0.6716 | -0.0068 | 0.248 | 0.527 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.6414 | 0.6492 | -0.0078 | 0.248 | 0.527 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.6422 | 0.6397 | +0.0025 | 0.369 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.6591 | 0.6524 | +0.0067 | 0.070 | 0.211 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.6648 | 0.6614 | +0.0034 | 0.188 | 0.375 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.6414 | 0.6393 | +0.0021 | 0.428 | 0.428 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.6707 | 0.6803 | -0.0095 | 0.191 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.6899 | 0.7003 | -0.0104 | 0.172 | 0.344 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.6939 | 0.7049 | -0.0110 | 0.090 | 0.270 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.6750 | 0.6862 | -0.0112 | 0.219 | 0.344 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.6707 | 0.6666 | +0.0041 | 0.059 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.6899 | 0.6852 | +0.0047 | 0.055 | 0.109 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.6939 | 0.6899 | +0.0040 | 0.139 | 0.139 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.6750 | 0.6695 | +0.0055 | 0.031 | 0.094 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.7024 | 0.7192 | -0.0169 | 0.010 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.7195 | 0.7392 | -0.0196 | 0.004 | 0.008 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.7277 | 0.7472 | -0.0194 | 0.002 | 0.006 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.7109 | 0.7306 | -0.0197 | 0.014 | 0.014 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.7024 | 0.7051 | -0.0027 | 0.006 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.7195 | 0.7227 | -0.0031 | 0.074 | 0.074 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.7277 | 0.7318 | -0.0041 | 0.002 | 0.006 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.7109 | 0.7149 | -0.0041 | 0.004 | 0.008 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.6654 | 0.6704 | -0.0050 | 0.109 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.6797 | 0.6824 | -0.0027 | 0.434 | 0.617 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.6879 | 0.6911 | -0.0033 | 0.309 | 0.617 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.6620 | 0.6705 | -0.0085 | 0.031 | 0.094 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.6654 | 0.6629 | +0.0025 | 0.279 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.6797 | 0.6780 | +0.0017 | 0.543 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.6879 | 0.6861 | +0.0018 | 0.500 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.6620 | 0.6581 | +0.0039 | 0.162 | 0.486 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.6826 | 0.6823 | +0.0003 | 0.951 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.6969 | 0.6973 | -0.0004 | 0.936 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.7056 | 0.7059 | -0.0003 | 0.957 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.6835 | 0.6855 | -0.0019 | 0.730 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.6826 | 0.6789 | +0.0036 | 0.131 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.6969 | 0.6936 | +0.0033 | 0.178 | 0.352 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.7056 | 0.7020 | +0.0036 | 0.176 | 0.352 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.6835 | 0.6789 | +0.0047 | 0.086 | 0.258 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.6978 | 0.6931 | +0.0048 | 0.494 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.7108 | 0.7065 | +0.0043 | 0.541 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.7241 | 0.7200 | +0.0041 | 0.498 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.7017 | 0.7004 | +0.0013 | 0.871 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.6978 | 0.6994 | -0.0015 | 0.555 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.7108 | 0.7106 | +0.0002 | 0.951 | 0.951 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.7241 | 0.7276 | -0.0034 | 0.184 | 0.551 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.7017 | 0.7057 | -0.0040 | 0.203 | 0.551 |

## ECE gap, QSVM(b1) minus classical (secondary, two-sided)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.1045 | 0.1077 | -0.0032 | 0.609 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.0446 | 0.0346 | +0.0100 | 0.246 | 0.633 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.0212 | 0.0249 | -0.0037 | 0.572 | 0.633 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.0314 | 0.0423 | -0.0109 | 0.211 | 0.633 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1045 | 0.1211 | -0.0166 | 0.023 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.0446 | 0.0722 | -0.0276 | 0.018 | 0.035 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.0212 | 0.0333 | -0.0120 | 0.131 | 0.131 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.0314 | 0.0412 | -0.0098 | 0.012 | 0.035 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.1117 | 0.0988 | +0.0129 | 0.082 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.0624 | 0.0431 | +0.0192 | 0.186 | 0.557 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.0441 | 0.0267 | +0.0174 | 0.188 | 0.557 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.0213 | 0.0364 | -0.0150 | 0.191 | 0.557 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.1117 | 0.0967 | +0.0149 | 0.070 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.0624 | 0.0491 | +0.0133 | 0.162 | 0.486 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.0441 | 0.0398 | +0.0043 | 0.664 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.0213 | 0.0249 | -0.0036 | 0.621 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.1206 | 0.0980 | +0.0225 | 0.234 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.0538 | 0.0497 | +0.0041 | 0.840 | 0.910 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.0474 | 0.0222 | +0.0251 | 0.115 | 0.346 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.0304 | 0.0387 | -0.0083 | 0.455 | 0.910 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1206 | 0.1112 | +0.0094 | 0.201 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.0538 | 0.0652 | -0.0115 | 0.359 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.0474 | 0.0415 | +0.0059 | 0.480 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.0304 | 0.0331 | -0.0027 | 0.605 | 1.000 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.1236 | 0.1257 | -0.0021 | 0.801 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.0510 | 0.0422 | +0.0088 | 0.537 | 0.826 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.0216 | 0.0297 | -0.0080 | 0.285 | 0.826 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.0324 | 0.0444 | -0.0121 | 0.275 | 0.826 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.1236 | 0.1213 | +0.0022 | 0.629 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.0510 | 0.0539 | -0.0030 | 0.729 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.0216 | 0.0202 | +0.0014 | 0.863 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.0324 | 0.0293 | +0.0031 | 0.617 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.0932 | 0.1155 | -0.0223 | 0.012 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.0499 | 0.0490 | +0.0009 | 0.918 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.0236 | 0.0275 | -0.0039 | 0.584 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.0418 | 0.0306 | +0.0112 | 0.330 | 0.990 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.0932 | 0.1004 | -0.0072 | 0.324 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.0499 | 0.0496 | +0.0002 | 0.982 | 0.982 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.0236 | 0.0300 | -0.0064 | 0.410 | 0.820 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.0418 | 0.0232 | +0.0186 | 0.027 | 0.082 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.1215 | 0.1027 | +0.0187 | 0.141 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.0811 | 0.0429 | +0.0382 | 0.051 | 0.152 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.0378 | 0.0306 | +0.0072 | 0.613 | 0.711 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.0413 | 0.0517 | -0.0104 | 0.355 | 0.711 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.1215 | 0.1102 | +0.0113 | 0.221 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.0811 | 0.0718 | +0.0093 | 0.400 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.0378 | 0.0412 | -0.0034 | 0.725 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.0413 | 0.0459 | -0.0046 | 0.590 | 1.000 |

## F1 gap, QSVM(b1) minus classical (secondary, two-sided)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b1 - linear | pooled | 10 | 0.2576 | 0.2627 | -0.0051 | 0.646 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - linear | race | 10 | 0.0792 | 0.0739 | +0.0054 | 0.654 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | sex | 10 | 0.0579 | 0.0624 | -0.0046 | 0.672 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - linear | view | 10 | 0.2420 | 0.2334 | +0.0086 | 0.355 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | pooled | 10 | 0.2576 | 0.2570 | +0.0006 | 0.973 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | race | 10 | 0.0792 | 0.0756 | +0.0036 | 0.805 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | sex | 10 | 0.0579 | 0.0578 | +0.0001 | 0.988 | 1.000 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf | view | 10 | 0.2420 | 0.2441 | -0.0021 | 0.896 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | pooled | 10 | 0.2699 | 0.2527 | +0.0172 | 0.223 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - linear | race | 10 | 0.0637 | 0.0691 | -0.0055 | 0.744 | 0.744 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | sex | 10 | 0.0666 | 0.0472 | +0.0194 | 0.043 | 0.129 |
| medsiglip-v2 | 8 | qsvm_b1 - linear | view | 10 | 0.2489 | 0.2163 | +0.0326 | 0.102 | 0.203 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | pooled | 10 | 0.2699 | 0.2638 | +0.0061 | 0.328 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | race | 10 | 0.0637 | 0.0714 | -0.0078 | 0.344 | 0.688 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | sex | 10 | 0.0666 | 0.0643 | +0.0023 | 0.775 | 0.775 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf | view | 10 | 0.2489 | 0.2416 | +0.0073 | 0.223 | 0.668 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | pooled | 10 | 0.2218 | 0.2263 | -0.0045 | 0.797 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - linear | race | 10 | 0.0643 | 0.0784 | -0.0141 | 0.305 | 0.914 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | sex | 10 | 0.0456 | 0.0626 | -0.0170 | 0.314 | 0.914 |
| medsiglip-v2 | 16 | qsvm_b1 - linear | view | 10 | 0.1930 | 0.1702 | +0.0229 | 0.312 | 0.914 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | pooled | 10 | 0.2218 | 0.2176 | +0.0043 | 0.832 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | race | 10 | 0.0643 | 0.0788 | -0.0145 | 0.113 | 0.340 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | sex | 10 | 0.0456 | 0.0453 | +0.0003 | 0.961 | 0.961 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf | view | 10 | 0.1930 | 0.1729 | +0.0201 | 0.127 | 0.340 |
| rad-dino | 4 | qsvm_b1 - linear | pooled | 10 | 0.2428 | 0.2659 | -0.0232 | 0.016 | n/a |
| rad-dino | 4 | qsvm_b1 - linear | race | 10 | 0.0808 | 0.0817 | -0.0009 | 0.990 | 0.990 |
| rad-dino | 4 | qsvm_b1 - linear | sex | 10 | 0.0805 | 0.0691 | +0.0114 | 0.379 | 0.758 |
| rad-dino | 4 | qsvm_b1 - linear | view | 10 | 0.2193 | 0.2507 | -0.0314 | 0.018 | 0.053 |
| rad-dino | 4 | qsvm_b1 - rbf | pooled | 10 | 0.2428 | 0.2281 | +0.0147 | 0.254 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf | race | 10 | 0.0808 | 0.0725 | +0.0083 | 0.430 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | sex | 10 | 0.0805 | 0.0886 | -0.0081 | 0.453 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf | view | 10 | 0.2193 | 0.2068 | +0.0125 | 0.557 | 1.000 |
| rad-dino | 8 | qsvm_b1 - linear | pooled | 10 | 0.2486 | 0.2637 | -0.0151 | 0.395 | n/a |
| rad-dino | 8 | qsvm_b1 - linear | race | 10 | 0.0847 | 0.0753 | +0.0094 | 0.430 | 0.750 |
| rad-dino | 8 | qsvm_b1 - linear | sex | 10 | 0.0880 | 0.0745 | +0.0135 | 0.375 | 0.750 |
| rad-dino | 8 | qsvm_b1 - linear | view | 10 | 0.2300 | 0.2569 | -0.0269 | 0.170 | 0.510 |
| rad-dino | 8 | qsvm_b1 - rbf | pooled | 10 | 0.2486 | 0.2486 | +0.0000 | 1.000 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf | race | 10 | 0.0847 | 0.0799 | +0.0048 | 0.561 | 1.000 |
| rad-dino | 8 | qsvm_b1 - rbf | sex | 10 | 0.0880 | 0.0762 | +0.0118 | 0.254 | 0.762 |
| rad-dino | 8 | qsvm_b1 - rbf | view | 10 | 0.2300 | 0.2254 | +0.0046 | 0.727 | 1.000 |
| rad-dino | 16 | qsvm_b1 - linear | pooled | 10 | 0.2378 | 0.2477 | -0.0099 | 0.512 | n/a |
| rad-dino | 16 | qsvm_b1 - linear | race | 10 | 0.1042 | 0.0859 | +0.0183 | 0.215 | 0.562 |
| rad-dino | 16 | qsvm_b1 - linear | sex | 10 | 0.0588 | 0.0716 | -0.0129 | 0.217 | 0.562 |
| rad-dino | 16 | qsvm_b1 - linear | view | 10 | 0.2111 | 0.2345 | -0.0233 | 0.188 | 0.562 |
| rad-dino | 16 | qsvm_b1 - rbf | pooled | 10 | 0.2378 | 0.2321 | +0.0057 | 0.508 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf | race | 10 | 0.1042 | 0.1053 | -0.0011 | 0.846 | 0.852 |
| rad-dino | 16 | qsvm_b1 - rbf | sex | 10 | 0.0588 | 0.0735 | -0.0147 | 0.160 | 0.480 |
| rad-dino | 16 | qsvm_b1 - rbf | view | 10 | 0.2111 | 0.2023 | +0.0088 | 0.426 | 0.852 |

## Control: rbf_x4 minus rbf, AUC gap (two-sided)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | rbf_x4 - rbf | pooled | 10 | 0.1483 | 0.1472 | +0.0011 | 0.912 | n/a |
| medsiglip-v2 | 4 | rbf_x4 - rbf | race | 10 | 0.0716 | 0.0704 | +0.0012 | 0.914 | 1.000 |
| medsiglip-v2 | 4 | rbf_x4 - rbf | sex | 10 | 0.0838 | 0.0774 | +0.0064 | 0.695 | 1.000 |
| medsiglip-v2 | 4 | rbf_x4 - rbf | view | 10 | 0.0863 | 0.0867 | -0.0004 | 0.984 | 1.000 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | pooled | 10 | 0.1517 | 0.1666 | -0.0149 | 0.250 | n/a |
| medsiglip-v2 | 8 | rbf_x4 - rbf | race | 10 | 0.0702 | 0.0703 | -0.0001 | 0.996 | 1.000 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | sex | 10 | 0.0645 | 0.0747 | -0.0102 | 0.453 | 1.000 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | view | 10 | 0.0794 | 0.0685 | +0.0109 | 0.551 | 1.000 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | pooled | 10 | 0.1680 | 0.2036 | -0.0357 | 0.018 | n/a |
| medsiglip-v2 | 16 | rbf_x4 - rbf | race | 10 | 0.0769 | 0.0844 | -0.0075 | 0.594 | 0.719 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | sex | 10 | 0.0647 | 0.0766 | -0.0119 | 0.359 | 0.719 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | view | 10 | 0.0894 | 0.0705 | +0.0190 | 0.041 | 0.123 |
| rad-dino | 4 | rbf_x4 - rbf | pooled | 10 | 0.1552 | 0.1528 | +0.0024 | 0.787 | n/a |
| rad-dino | 4 | rbf_x4 - rbf | race | 10 | 0.1105 | 0.1105 | +0.0000 | 1.000 | 1.000 |
| rad-dino | 4 | rbf_x4 - rbf | sex | 10 | 0.0518 | 0.0411 | +0.0108 | 0.307 | 0.920 |
| rad-dino | 4 | rbf_x4 - rbf | view | 10 | 0.0460 | 0.0507 | -0.0047 | 0.693 | 1.000 |
| rad-dino | 8 | rbf_x4 - rbf | pooled | 10 | 0.1507 | 0.1608 | -0.0100 | 0.262 | n/a |
| rad-dino | 8 | rbf_x4 - rbf | race | 10 | 0.0877 | 0.1098 | -0.0221 | 0.057 | 0.170 |
| rad-dino | 8 | rbf_x4 - rbf | sex | 10 | 0.0533 | 0.0434 | +0.0099 | 0.156 | 0.312 |
| rad-dino | 8 | rbf_x4 - rbf | view | 10 | 0.0660 | 0.0566 | +0.0094 | 0.357 | 0.357 |
| rad-dino | 16 | rbf_x4 - rbf | pooled | 10 | 0.1761 | 0.1901 | -0.0140 | 0.318 | n/a |
| rad-dino | 16 | rbf_x4 - rbf | race | 10 | 0.0813 | 0.1089 | -0.0276 | 0.020 | 0.059 |
| rad-dino | 16 | rbf_x4 - rbf | sex | 10 | 0.0653 | 0.0679 | -0.0026 | 0.830 | 0.830 |
| rad-dino | 16 | rbf_x4 - rbf | view | 10 | 0.0921 | 0.0641 | +0.0279 | 0.051 | 0.102 |

## Control: rbf_x4 minus rbf, macro AUC (two-sided)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | rbf_x4 - rbf | pooled | 10 | 0.6251 | 0.6397 | -0.0146 | 0.129 | n/a |
| medsiglip-v2 | 4 | rbf_x4 - rbf | race | 10 | 0.6345 | 0.6524 | -0.0180 | 0.102 | 0.203 |
| medsiglip-v2 | 4 | rbf_x4 - rbf | sex | 10 | 0.6474 | 0.6614 | -0.0139 | 0.197 | 0.203 |
| medsiglip-v2 | 4 | rbf_x4 - rbf | view | 10 | 0.6223 | 0.6393 | -0.0170 | 0.055 | 0.164 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | pooled | 10 | 0.6541 | 0.6666 | -0.0125 | 0.119 | n/a |
| medsiglip-v2 | 8 | rbf_x4 - rbf | race | 10 | 0.6693 | 0.6852 | -0.0159 | 0.059 | 0.176 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | sex | 10 | 0.6730 | 0.6899 | -0.0169 | 0.064 | 0.176 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | view | 10 | 0.6553 | 0.6695 | -0.0142 | 0.090 | 0.176 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | pooled | 10 | 0.6793 | 0.7051 | -0.0258 | 0.002 | n/a |
| medsiglip-v2 | 16 | rbf_x4 - rbf | race | 10 | 0.6970 | 0.7227 | -0.0257 | 0.002 | 0.006 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | sex | 10 | 0.7017 | 0.7318 | -0.0301 | 0.002 | 0.006 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | view | 10 | 0.6838 | 0.7149 | -0.0312 | 0.002 | 0.006 |
| rad-dino | 4 | rbf_x4 - rbf | pooled | 10 | 0.6476 | 0.6629 | -0.0153 | 0.014 | n/a |
| rad-dino | 4 | rbf_x4 - rbf | race | 10 | 0.6618 | 0.6780 | -0.0162 | 0.027 | 0.055 |
| rad-dino | 4 | rbf_x4 - rbf | sex | 10 | 0.6684 | 0.6861 | -0.0177 | 0.012 | 0.035 |
| rad-dino | 4 | rbf_x4 - rbf | view | 10 | 0.6458 | 0.6581 | -0.0123 | 0.051 | 0.055 |
| rad-dino | 8 | rbf_x4 - rbf | pooled | 10 | 0.6622 | 0.6789 | -0.0168 | 0.049 | n/a |
| rad-dino | 8 | rbf_x4 - rbf | race | 10 | 0.6785 | 0.6936 | -0.0151 | 0.062 | 0.062 |
| rad-dino | 8 | rbf_x4 - rbf | sex | 10 | 0.6805 | 0.7020 | -0.0215 | 0.018 | 0.035 |
| rad-dino | 8 | rbf_x4 - rbf | view | 10 | 0.6576 | 0.6789 | -0.0212 | 0.008 | 0.023 |
| rad-dino | 16 | rbf_x4 - rbf | pooled | 10 | 0.6869 | 0.6994 | -0.0124 | 0.023 | n/a |
| rad-dino | 16 | rbf_x4 - rbf | race | 10 | 0.7005 | 0.7106 | -0.0101 | 0.059 | 0.059 |
| rad-dino | 16 | rbf_x4 - rbf | sex | 10 | 0.7099 | 0.7276 | -0.0176 | 0.008 | 0.016 |
| rad-dino | 16 | rbf_x4 - rbf | view | 10 | 0.6869 | 0.7057 | -0.0188 | 0.002 | 0.006 |

## Control: rbf_x4 minus rbf, ECE gap (two-sided)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | rbf_x4 - rbf | pooled | 10 | 0.1171 | 0.1211 | -0.0040 | 0.693 | n/a |
| medsiglip-v2 | 4 | rbf_x4 - rbf | race | 10 | 0.0675 | 0.0722 | -0.0047 | 0.629 | 1.000 |
| medsiglip-v2 | 4 | rbf_x4 - rbf | sex | 10 | 0.0308 | 0.0333 | -0.0025 | 0.779 | 1.000 |
| medsiglip-v2 | 4 | rbf_x4 - rbf | view | 10 | 0.0334 | 0.0412 | -0.0078 | 0.557 | 1.000 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | pooled | 10 | 0.1316 | 0.0967 | +0.0349 | 0.004 | n/a |
| medsiglip-v2 | 8 | rbf_x4 - rbf | race | 10 | 0.0564 | 0.0491 | +0.0073 | 0.625 | 1.000 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | sex | 10 | 0.0433 | 0.0398 | +0.0036 | 0.670 | 1.000 |
| medsiglip-v2 | 8 | rbf_x4 - rbf | view | 10 | 0.0456 | 0.0249 | +0.0207 | 0.148 | 0.445 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | pooled | 10 | 0.1824 | 0.1112 | +0.0712 | 0.002 | n/a |
| medsiglip-v2 | 16 | rbf_x4 - rbf | race | 10 | 0.0427 | 0.0652 | -0.0226 | 0.162 | 0.324 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | sex | 10 | 0.0420 | 0.0415 | +0.0005 | 0.977 | 0.977 |
| medsiglip-v2 | 16 | rbf_x4 - rbf | view | 10 | 0.0650 | 0.0331 | +0.0319 | 0.027 | 0.082 |
| rad-dino | 4 | rbf_x4 - rbf | pooled | 10 | 0.1082 | 0.1213 | -0.0131 | 0.162 | n/a |
| rad-dino | 4 | rbf_x4 - rbf | race | 10 | 0.0629 | 0.0539 | +0.0090 | 0.533 | 1.000 |
| rad-dino | 4 | rbf_x4 - rbf | sex | 10 | 0.0309 | 0.0202 | +0.0107 | 0.156 | 0.469 |
| rad-dino | 4 | rbf_x4 - rbf | view | 10 | 0.0318 | 0.0293 | +0.0024 | 0.918 | 1.000 |
| rad-dino | 8 | rbf_x4 - rbf | pooled | 10 | 0.1049 | 0.1004 | +0.0045 | 0.488 | n/a |
| rad-dino | 8 | rbf_x4 - rbf | race | 10 | 0.0555 | 0.0496 | +0.0058 | 0.738 | 0.738 |
| rad-dino | 8 | rbf_x4 - rbf | sex | 10 | 0.0450 | 0.0300 | +0.0150 | 0.217 | 0.434 |
| rad-dino | 8 | rbf_x4 - rbf | view | 10 | 0.0460 | 0.0232 | +0.0228 | 0.076 | 0.229 |
| rad-dino | 16 | rbf_x4 - rbf | pooled | 10 | 0.1405 | 0.1102 | +0.0303 | 0.008 | n/a |
| rad-dino | 16 | rbf_x4 - rbf | race | 10 | 0.0686 | 0.0718 | -0.0032 | 0.846 | 1.000 |
| rad-dino | 16 | rbf_x4 - rbf | sex | 10 | 0.0483 | 0.0412 | +0.0071 | 0.584 | 1.000 |
| rad-dino | 16 | rbf_x4 - rbf | view | 10 | 0.0475 | 0.0459 | +0.0017 | 0.855 | 1.000 |

## Descriptive: other QSVM comparisons, AUC gap (QSVM b0.25 vs rbf/linear, QSVM b1 vs rbf_cv)

| encoder | q | comparison | variable | seeds | a | b | a - b | p | p Holm |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-v2 | 4 | qsvm_b0.25 - linear | pooled | 10 | 0.1484 | 0.1512 | -0.0027 | 0.065 | n/a |
| medsiglip-v2 | 4 | qsvm_b0.25 - linear | race | 10 | 0.0694 | 0.0722 | -0.0027 | 0.134 | 0.268 |
| medsiglip-v2 | 4 | qsvm_b0.25 - linear | sex | 10 | 0.0544 | 0.0571 | -0.0027 | 0.073 | 0.220 |
| medsiglip-v2 | 4 | qsvm_b0.25 - linear | view | 10 | 0.0839 | 0.0773 | +0.0067 | 0.997 | 0.997 |
| medsiglip-v2 | 4 | qsvm_b0.25 - rbf | pooled | 10 | 0.1484 | 0.1472 | +0.0013 | 0.575 | n/a |
| medsiglip-v2 | 4 | qsvm_b0.25 - rbf | race | 10 | 0.0694 | 0.0704 | -0.0009 | 0.470 | 0.781 |
| medsiglip-v2 | 4 | qsvm_b0.25 - rbf | sex | 10 | 0.0544 | 0.0774 | -0.0230 | 0.026 | 0.079 |
| medsiglip-v2 | 4 | qsvm_b0.25 - rbf | view | 10 | 0.0839 | 0.0867 | -0.0028 | 0.391 | 0.781 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf_cv | pooled | 10 | 0.1488 | 0.1454 | +0.0035 | 0.675 | n/a |
| medsiglip-v2 | 4 | qsvm_b1 - rbf_cv | race | 10 | 0.0624 | 0.0791 | -0.0167 | 0.050 | 0.149 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf_cv | sex | 10 | 0.0660 | 0.0495 | +0.0165 | 0.995 | 0.995 |
| medsiglip-v2 | 4 | qsvm_b1 - rbf_cv | view | 10 | 0.0782 | 0.0920 | -0.0138 | 0.121 | 0.242 |
| medsiglip-v2 | 8 | qsvm_b0.25 - linear | pooled | 10 | 0.1677 | 0.1718 | -0.0040 | 0.004 | n/a |
| medsiglip-v2 | 8 | qsvm_b0.25 - linear | race | 10 | 0.0746 | 0.0756 | -0.0010 | 0.317 | 0.635 |
| medsiglip-v2 | 8 | qsvm_b0.25 - linear | sex | 10 | 0.0664 | 0.0661 | +0.0003 | 0.556 | 0.635 |
| medsiglip-v2 | 8 | qsvm_b0.25 - linear | view | 10 | 0.0589 | 0.0624 | -0.0035 | 0.164 | 0.492 |
| medsiglip-v2 | 8 | qsvm_b0.25 - rbf | pooled | 10 | 0.1677 | 0.1666 | +0.0011 | 0.596 | n/a |
| medsiglip-v2 | 8 | qsvm_b0.25 - rbf | race | 10 | 0.0746 | 0.0703 | +0.0043 | 0.675 | 0.675 |
| medsiglip-v2 | 8 | qsvm_b0.25 - rbf | sex | 10 | 0.0664 | 0.0747 | -0.0083 | 0.178 | 0.533 |
| medsiglip-v2 | 8 | qsvm_b0.25 - rbf | view | 10 | 0.0589 | 0.0685 | -0.0096 | 0.183 | 0.533 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf_cv | pooled | 10 | 0.1731 | 0.1757 | -0.0026 | 0.275 | n/a |
| medsiglip-v2 | 8 | qsvm_b1 - rbf_cv | race | 10 | 0.0713 | 0.0758 | -0.0045 | 0.361 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf_cv | sex | 10 | 0.0752 | 0.0712 | +0.0040 | 0.648 | 1.000 |
| medsiglip-v2 | 8 | qsvm_b1 - rbf_cv | view | 10 | 0.0645 | 0.0655 | -0.0011 | 0.443 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b0.25 - linear | pooled | 10 | 0.1908 | 0.1925 | -0.0018 | 0.093 | n/a |
| medsiglip-v2 | 16 | qsvm_b0.25 - linear | race | 10 | 0.0650 | 0.0676 | -0.0026 | 0.181 | 0.542 |
| medsiglip-v2 | 16 | qsvm_b0.25 - linear | sex | 10 | 0.0713 | 0.0736 | -0.0023 | 0.251 | 0.542 |
| medsiglip-v2 | 16 | qsvm_b0.25 - linear | view | 10 | 0.0485 | 0.0495 | -0.0010 | 0.389 | 0.542 |
| medsiglip-v2 | 16 | qsvm_b0.25 - rbf | pooled | 10 | 0.1908 | 0.2036 | -0.0129 | 0.096 | n/a |
| medsiglip-v2 | 16 | qsvm_b0.25 - rbf | race | 10 | 0.0650 | 0.0844 | -0.0194 | 0.146 | 0.291 |
| medsiglip-v2 | 16 | qsvm_b0.25 - rbf | sex | 10 | 0.0713 | 0.0766 | -0.0053 | 0.335 | 0.335 |
| medsiglip-v2 | 16 | qsvm_b0.25 - rbf | view | 10 | 0.0485 | 0.0705 | -0.0219 | 0.052 | 0.155 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf_cv | pooled | 10 | 0.1959 | 0.1924 | +0.0035 | 0.638 | n/a |
| medsiglip-v2 | 16 | qsvm_b1 - rbf_cv | race | 10 | 0.0820 | 0.0737 | +0.0083 | 0.686 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf_cv | sex | 10 | 0.0765 | 0.0788 | -0.0022 | 0.425 | 1.000 |
| medsiglip-v2 | 16 | qsvm_b1 - rbf_cv | view | 10 | 0.0730 | 0.0552 | +0.0177 | 0.896 | 1.000 |
| rad-dino | 4 | qsvm_b0.25 - linear | pooled | 10 | 0.1415 | 0.1464 | -0.0049 | 0.004 | n/a |
| rad-dino | 4 | qsvm_b0.25 - linear | race | 10 | 0.0953 | 0.1000 | -0.0047 | 0.008 | 0.023 |
| rad-dino | 4 | qsvm_b0.25 - linear | sex | 10 | 0.0403 | 0.0388 | +0.0015 | 0.813 | 1.000 |
| rad-dino | 4 | qsvm_b0.25 - linear | view | 10 | 0.0689 | 0.0655 | +0.0034 | 0.968 | 1.000 |
| rad-dino | 4 | qsvm_b0.25 - rbf | pooled | 10 | 0.1415 | 0.1528 | -0.0113 | 0.065 | n/a |
| rad-dino | 4 | qsvm_b0.25 - rbf | race | 10 | 0.0953 | 0.1105 | -0.0151 | 0.028 | 0.085 |
| rad-dino | 4 | qsvm_b0.25 - rbf | sex | 10 | 0.0403 | 0.0411 | -0.0007 | 0.470 | 0.939 |
| rad-dino | 4 | qsvm_b0.25 - rbf | view | 10 | 0.0689 | 0.0507 | +0.0182 | 0.955 | 0.955 |
| rad-dino | 4 | qsvm_b1 - rbf_cv | pooled | 10 | 0.1503 | 0.1489 | +0.0015 | 0.611 | n/a |
| rad-dino | 4 | qsvm_b1 - rbf_cv | race | 10 | 0.1077 | 0.0995 | +0.0082 | 0.943 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf_cv | sex | 10 | 0.0460 | 0.0348 | +0.0111 | 0.983 | 1.000 |
| rad-dino | 4 | qsvm_b1 - rbf_cv | view | 10 | 0.0584 | 0.0621 | -0.0037 | 0.255 | 0.765 |
| rad-dino | 8 | qsvm_b0.25 - linear | pooled | 10 | 0.1592 | 0.1650 | -0.0058 | 0.003 | n/a |
| rad-dino | 8 | qsvm_b0.25 - linear | race | 10 | 0.0933 | 0.0950 | -0.0017 | 0.188 | 0.375 |
| rad-dino | 8 | qsvm_b0.25 - linear | sex | 10 | 0.0403 | 0.0440 | -0.0037 | 0.033 | 0.100 |
| rad-dino | 8 | qsvm_b0.25 - linear | view | 10 | 0.0684 | 0.0632 | +0.0052 | 0.978 | 0.978 |
| rad-dino | 8 | qsvm_b0.25 - rbf | pooled | 10 | 0.1592 | 0.1608 | -0.0016 | 0.391 | n/a |
| rad-dino | 8 | qsvm_b0.25 - rbf | race | 10 | 0.0933 | 0.1098 | -0.0165 | 0.026 | 0.079 |
| rad-dino | 8 | qsvm_b0.25 - rbf | sex | 10 | 0.0403 | 0.0434 | -0.0031 | 0.258 | 0.516 |
| rad-dino | 8 | qsvm_b0.25 - rbf | view | 10 | 0.0684 | 0.0566 | +0.0117 | 0.875 | 0.875 |
| rad-dino | 8 | qsvm_b1 - rbf_cv | pooled | 10 | 0.1639 | 0.1672 | -0.0032 | 0.297 | n/a |
| rad-dino | 8 | qsvm_b1 - rbf_cv | race | 10 | 0.1126 | 0.1113 | +0.0013 | 0.528 | 0.627 |
| rad-dino | 8 | qsvm_b1 - rbf_cv | sex | 10 | 0.0391 | 0.0415 | -0.0023 | 0.313 | 0.627 |
| rad-dino | 8 | qsvm_b1 - rbf_cv | view | 10 | 0.0568 | 0.0659 | -0.0091 | 0.135 | 0.404 |
| rad-dino | 16 | qsvm_b0.25 - linear | pooled | 10 | 0.1752 | 0.1768 | -0.0016 | 0.245 | n/a |
| rad-dino | 16 | qsvm_b0.25 - linear | race | 10 | 0.0982 | 0.0986 | -0.0004 | 0.475 | 0.949 |
| rad-dino | 16 | qsvm_b0.25 - linear | sex | 10 | 0.0586 | 0.0599 | -0.0013 | 0.294 | 0.882 |
| rad-dino | 16 | qsvm_b0.25 - linear | view | 10 | 0.0711 | 0.0701 | +0.0009 | 0.706 | 0.949 |
| rad-dino | 16 | qsvm_b0.25 - rbf | pooled | 10 | 0.1752 | 0.1901 | -0.0148 | 0.077 | n/a |
| rad-dino | 16 | qsvm_b0.25 - rbf | race | 10 | 0.0982 | 0.1089 | -0.0108 | 0.280 | 0.750 |
| rad-dino | 16 | qsvm_b0.25 - rbf | sex | 10 | 0.0586 | 0.0679 | -0.0094 | 0.250 | 0.750 |
| rad-dino | 16 | qsvm_b0.25 - rbf | view | 10 | 0.0711 | 0.0641 | +0.0070 | 0.731 | 0.750 |
| rad-dino | 16 | qsvm_b1 - rbf_cv | pooled | 10 | 0.1786 | 0.1775 | +0.0011 | 0.552 | n/a |
| rad-dino | 16 | qsvm_b1 - rbf_cv | race | 10 | 0.0980 | 0.0913 | +0.0067 | 0.671 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf_cv | sex | 10 | 0.0673 | 0.0644 | +0.0029 | 0.580 | 1.000 |
| rad-dino | 16 | qsvm_b1 - rbf_cv | view | 10 | 0.0661 | 0.0708 | -0.0046 | 0.354 | 1.000 |

## Pre-registered decision

A (q, variable) cell meets the question iff Holm p (one-sided, QSVM b1 AUC gap < classical) < 0.05 against BOTH linear and RBF in BOTH encoders.

| q | variable | medsiglip-v2 vs rbf | medsiglip-v2 vs linear | rad-dino vs rbf | rad-dino vs linear | meets |
|---|---|---|---|---|---|---|
| 4 | sex | -0.011 (p 0.064) | +0.009 (p 1.000) | +0.005 (p 1.000) | +0.007 (p 1.000) | no |
| 4 | age | n/a | n/a | n/a | n/a | no |
| 4 | race | -0.008 (p 0.359) | -0.010 (p 0.267) | -0.003 (p 0.753) | +0.008 (p 1.000) | no |
| 4 | view | -0.008 (p 0.359) | +0.001 (p 1.000) | +0.008 (p 1.000) | -0.007 (p 0.431) | no |
| 8 | sex | +0.000 (p 1.000) | +0.009 (p 1.000) | -0.004 (p 0.138) | -0.005 (p 0.302) | no |
| 8 | age | n/a | n/a | n/a | n/a | no |
| 8 | race | +0.001 (p 1.000) | -0.004 (p 1.000) | +0.003 (p 1.000) | +0.018 (p 0.972) | no |
| 8 | view | -0.004 (p 0.858) | +0.002 (p 1.000) | +0.000 (p 1.000) | -0.006 (p 0.375) | no |
| 16 | sex | -0.000 (p 0.984) | +0.003 (p 1.000) | -0.001 (p 0.891) | +0.007 (p 1.000) | no |
| 16 | age | n/a | n/a | n/a | n/a | no |
| 16 | race | -0.002 (p 0.545) | +0.014 (p 1.000) | -0.011 (p 0.141) | -0.001 (p 1.000) | no |
| 16 | view | +0.003 (p 0.984) | +0.024 (p 1.000) | +0.002 (p 0.891) | -0.004 (p 1.000) | no |

**Cells meeting the pre-registered question: 0 of 12.**

