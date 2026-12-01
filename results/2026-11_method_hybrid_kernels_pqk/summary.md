# Hybrid kernel sets and projected quantum kernels (issue #60)

Mean minority-class F1 over 10 seeds; bar = best classical method by mean F1 per cell. Contrasts: paired, sign-flip p, Holm within each contrast type.

## medsiglip-448-v2, q = 4 (bar: linear, 0.511)

| method | mean F1 | delta vs bar | Holm p |
|---|---|---|---|
| linear | 0.511 |  |  |
| single_bsp_b0.25 | 0.508 |  |  |
| bsp_b1 | 0.506 |  |  |
| single_bsp_b1 | 0.506 |  |  |
| Q8_cv_select | 0.501 | -0.009 | 1.000 |
| H_cka_select | 0.500 | -0.010 | 1.000 |
| single_zz_r1_b0.5 | 0.500 |  |  |
| C_cv_select | 0.499 |  |  |
| Q8_cka_select | 0.499 | -0.012 | 1.000 |
| H_cv_select | 0.498 | -0.012 | 1.000 |
| C_cka_select | 0.498 |  |  |
| rbf_scale | 0.498 |  |  |
| Q8_avg | 0.498 | -0.013 | 1.000 |
| C_cka_weight | 0.498 |  |  |
| single_hwe_r2_b0.5 | 0.497 |  |  |
| Q8_cka_weight | 0.496 | -0.014 | 1.000 |
| rbf_cv | 0.495 |  |  |
| C_avg | 0.495 |  |  |
| H_cka_weight | 0.493 | -0.017 | 1.000 |
| single_hwe_r2_b1 | 0.493 |  |  |
| H_avg | 0.492 | -0.018 | 1.000 |
| pqk_hwe_cv | 0.492 | -0.019 | 1.000 |
| pqk_bsp_med | 0.489 | -0.021 | 1.000 |
| pqk_zz_cv | 0.489 | -0.022 | 1.000 |
| pqk_bsp_cv | 0.487 | -0.024 | 1.000 |
| single_zz_r2_b0.5 | 0.485 |  |  |
| single_bsp_r3 | 0.485 |  |  |
| single_bsp_r2 | 0.484 |  |  |

## medsiglip-448-v2, q = 8 (bar: rbf_cv, 0.529)

| method | mean F1 | delta vs bar | Holm p |
|---|---|---|---|
| pqk_bsp_med | 0.533 | +0.004 | 1.000 |
| rbf_cv | 0.529 |  |  |
| C_cka_select | 0.528 |  |  |
| rbf_scale | 0.527 |  |  |
| Q8_cka_select | 0.527 | -0.002 | 1.000 |
| H_cka_select | 0.527 | -0.002 | 1.000 |
| C_cv_select | 0.527 |  |  |
| linear | 0.526 |  |  |
| C_cka_weight | 0.525 |  |  |
| C_avg | 0.525 |  |  |
| pqk_bsp_cv | 0.524 | -0.005 | 1.000 |
| single_hwe_r2_b0.5 | 0.524 |  |  |
| single_bsp_b0.25 | 0.523 |  |  |
| H_cv_select | 0.523 | -0.006 | 1.000 |
| single_bsp_b1 | 0.523 |  |  |
| bsp_b1 | 0.523 |  |  |
| Q8_cv_select | 0.521 | -0.008 | 1.000 |
| Q8_cka_weight | 0.520 | -0.009 | 1.000 |
| single_bsp_r2 | 0.519 |  |  |
| Q8_avg | 0.518 | -0.011 | 1.000 |
| H_cka_weight | 0.518 | -0.011 | 1.000 |
| H_avg | 0.518 | -0.011 | 1.000 |
| pqk_hwe_cv | 0.516 | -0.013 | 1.000 |
| single_hwe_r2_b1 | 0.508 |  |  |
| single_bsp_r3 | 0.504 |  |  |
| single_zz_r1_b0.5 | 0.499 |  |  |
| single_zz_r2_b0.5 | 0.479 |  |  |
| pqk_zz_cv | 0.474 | -0.055 | 0.266 |

## medsiglip-448-v2, q = 12 (bar: C_cv_select, 0.572)

| method | mean F1 | delta vs bar | Holm p |
|---|---|---|---|
| C_cv_select | 0.572 |  |  |
| rbf_cv | 0.571 |  |  |
| H_cka_weight | 0.568 | -0.005 | 1.000 |
| Q8_cka_select | 0.568 | -0.005 | 1.000 |
| rbf_scale | 0.568 |  |  |
| H_cv_select | 0.567 | -0.006 | 1.000 |
| C_cka_select | 0.567 |  |  |
| H_cka_select | 0.567 | -0.006 | 1.000 |
| single_bsp_b1 | 0.565 |  |  |
| bsp_b1 | 0.565 |  |  |
| Q8_cka_weight | 0.564 | -0.008 | 1.000 |
| single_hwe_r2_b0.5 | 0.564 |  |  |
| C_avg | 0.563 |  |  |
| C_cka_weight | 0.562 |  |  |
| Q8_cv_select | 0.561 | -0.011 | 1.000 |
| H_avg | 0.560 | -0.012 | 1.000 |
| pqk_bsp_cv | 0.559 | -0.014 | 0.266 |
| linear | 0.558 |  |  |
| single_bsp_b0.25 | 0.557 |  |  |
| pqk_bsp_med | 0.557 | -0.016 | 0.500 |
| Q8_avg | 0.555 | -0.018 | 1.000 |
| single_bsp_r2 | 0.552 |  |  |
| pqk_hwe_cv | 0.536 | -0.037 | 0.141 |
| single_bsp_r3 | 0.533 |  |  |
| single_hwe_r2_b1 | 0.525 |  |  |
| pqk_zz_cv | 0.474 | -0.098 | 0.141 |
| single_zz_r1_b0.5 | 0.472 |  |  |
| single_zz_r2_b0.5 | 0.414 |  |  |

## rad-dino, q = 4 (bar: rbf_scale, 0.533)

| method | mean F1 | delta vs bar | Holm p |
|---|---|---|---|
| H_cv_select | 0.536 | +0.003 | 1.000 |
| single_bsp_r3 | 0.534 |  |  |
| Q8_cv_select | 0.533 | +0.000 | 1.000 |
| rbf_scale | 0.533 |  |  |
| single_zz_r1_b0.5 | 0.533 |  |  |
| H_cka_weight | 0.533 | -0.000 | 1.000 |
| single_bsp_r2 | 0.531 |  |  |
| H_avg | 0.530 | -0.003 | 1.000 |
| Q8_cka_weight | 0.528 | -0.005 | 1.000 |
| C_cka_weight | 0.527 |  |  |
| rbf_cv | 0.527 |  |  |
| single_hwe_r2_b1 | 0.527 |  |  |
| Q8_avg | 0.527 | -0.006 | 1.000 |
| C_cv_select | 0.527 |  |  |
| C_avg | 0.526 |  |  |
| H_cka_select | 0.524 | -0.009 | 1.000 |
| Q8_cka_select | 0.524 | -0.009 | 1.000 |
| pqk_hwe_cv | 0.522 | -0.011 | 1.000 |
| single_bsp_b1 | 0.522 |  |  |
| bsp_b1 | 0.522 |  |  |
| pqk_bsp_med | 0.520 | -0.013 | 1.000 |
| single_zz_r2_b0.5 | 0.518 |  |  |
| single_hwe_r2_b0.5 | 0.517 |  |  |
| C_cka_select | 0.516 |  |  |
| single_bsp_b0.25 | 0.515 |  |  |
| pqk_bsp_cv | 0.514 | -0.019 | 0.266 |
| linear | 0.512 |  |  |
| pqk_zz_cv | 0.476 | -0.057 | 0.266 |

## rad-dino, q = 8 (bar: C_avg, 0.536)

| method | mean F1 | delta vs bar | Holm p |
|---|---|---|---|
| H_avg | 0.547 | +0.012 | 1.000 |
| Q8_cka_weight | 0.545 | +0.009 | 1.000 |
| single_hwe_r2_b0.5 | 0.545 |  |  |
| Q8_cv_select | 0.544 | +0.008 | 1.000 |
| H_cka_weight | 0.543 | +0.008 | 1.000 |
| Q8_avg | 0.541 | +0.006 | 1.000 |
| single_bsp_r3 | 0.541 |  |  |
| bsp_b1 | 0.539 |  |  |
| single_bsp_b1 | 0.539 |  |  |
| C_avg | 0.536 |  |  |
| C_cka_select | 0.535 |  |  |
| rbf_scale | 0.535 |  |  |
| C_cka_weight | 0.535 |  |  |
| single_bsp_r2 | 0.534 |  |  |
| H_cka_select | 0.533 | -0.003 | 1.000 |
| Q8_cka_select | 0.533 | -0.003 | 1.000 |
| H_cv_select | 0.532 | -0.003 | 1.000 |
| single_hwe_r2_b1 | 0.532 |  |  |
| rbf_cv | 0.530 |  |  |
| pqk_bsp_med | 0.529 | -0.007 | 1.000 |
| single_bsp_b0.25 | 0.529 |  |  |
| C_cv_select | 0.528 |  |  |
| linear | 0.524 |  |  |
| pqk_hwe_cv | 0.523 | -0.013 | 1.000 |
| pqk_bsp_cv | 0.523 | -0.013 | 1.000 |
| single_zz_r1_b0.5 | 0.515 |  |  |
| single_zz_r2_b0.5 | 0.506 |  |  |
| pqk_zz_cv | 0.456 | -0.080 | 0.141 |

## rad-dino, q = 12 (bar: rbf_cv, 0.547)

| method | mean F1 | delta vs bar | Holm p |
|---|---|---|---|
| H_cv_select | 0.548 | +0.001 | 1.000 |
| rbf_cv | 0.547 |  |  |
| Q8_cv_select | 0.547 | -0.000 | 1.000 |
| C_cv_select | 0.546 |  |  |
| C_cka_select | 0.545 |  |  |
| C_avg | 0.544 |  |  |
| H_cka_weight | 0.543 | -0.004 | 1.000 |
| bsp_b1 | 0.542 |  |  |
| single_bsp_b1 | 0.542 |  |  |
| Q8_cka_select | 0.542 | -0.005 | 1.000 |
| H_cka_select | 0.542 | -0.005 | 1.000 |
| single_hwe_r2_b0.5 | 0.542 |  |  |
| H_avg | 0.541 | -0.006 | 1.000 |
| single_bsp_b0.25 | 0.541 |  |  |
| rbf_scale | 0.540 |  |  |
| Q8_avg | 0.540 | -0.007 | 1.000 |
| C_cka_weight | 0.539 |  |  |
| Q8_cka_weight | 0.537 | -0.010 | 1.000 |
| linear | 0.536 |  |  |
| pqk_bsp_cv | 0.532 | -0.015 | 1.000 |
| pqk_bsp_med | 0.532 | -0.015 | 1.000 |
| pqk_hwe_cv | 0.531 | -0.015 | 1.000 |
| single_bsp_r2 | 0.531 |  |  |
| single_hwe_r2_b1 | 0.527 |  |  |
| single_bsp_r3 | 0.527 |  |  |
| single_zz_r1_b0.5 | 0.481 |  |  |
| pqk_zz_cv | 0.467 | -0.080 | 0.141 |
| single_zz_r2_b0.5 | 0.441 |  |  |

## Geometry against the RBF (training rows)

| model | q | kernel | g_rbf_to_k | g_k_to_rbf | eff_rank | cka |
|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 4 | bsp_b1 | 1.357 | 1.247 | 6.634 | 0.058 |
| medsiglip-448-v2 | 4 | pqk_bsp_med | 1.486 | 1.492 | 9.866 | 0.055 |
| medsiglip-448-v2 | 8 | bsp_b1 | 1.176 | 0.972 | 27.202 | 0.062 |
| medsiglip-448-v2 | 8 | pqk_bsp_med | 1.648 | 1.302 | 18.227 | 0.059 |
| medsiglip-448-v2 | 12 | bsp_b1 | 1.083 | 1.088 | 90.382 | 0.066 |
| medsiglip-448-v2 | 12 | pqk_bsp_med | 1.675 | 1.195 | 26.616 | 0.062 |
| rad-dino | 4 | bsp_b1 | 1.416 | 1.35 | 4.814 | 0.059 |
| rad-dino | 4 | pqk_bsp_med | 1.478 | 1.398 | 10.172 | 0.049 |
| rad-dino | 8 | bsp_b1 | 1.206 | 1.032 | 16.909 | 0.051 |
| rad-dino | 8 | pqk_bsp_med | 1.602 | 1.281 | 19.058 | 0.05 |
| rad-dino | 12 | bsp_b1 | 1.144 | 1.106 | 53.402 | 0.049 |
| rad-dino | 12 | pqk_bsp_med | 1.563 | 1.186 | 28.259 | 0.052 |

## Which kernel the selection rules pick (count over all cells and seeds)

| method | kernel | n |
|---|---|---|
| C_cka_select | rbf_g0.25 | 20 |
| C_cka_select | rbf_g1/2 | 19 |
| C_cka_select | rbf_g1 | 13 |
| C_cka_select | rbf_g1/16 | 4 |
| C_cka_select | poly3 | 3 |
| C_cka_select | linear | 1 |
| C_cv_select | linear | 10 |
| C_cv_select | rbf_g0.25 | 10 |
| C_cv_select | rbf_g1/16 | 9 |
| C_cv_select | rbf_g1/2 | 9 |
| C_cv_select | poly3 | 7 |
| C_cv_select | rbf_g1 | 7 |
| C_cv_select | poly2 | 6 |
| C_cv_select | laplacian | 1 |
| C_cv_select | rbf_g2 | 1 |
| H_cka_select | bsp_b0.25 | 31 |
| H_cka_select | bsp_b1 | 19 |
| H_cka_select | bsp_r3 | 6 |
| H_cka_select | rbf_g0.25 | 2 |
| H_cka_select | hwe_r2_b0.5 | 1 |
| H_cka_select | rbf_g1 | 1 |
| H_cv_select | rbf_g0.25 | 20 |
| H_cv_select | bsp_b0.25 | 15 |
| H_cv_select | bsp_b1 | 7 |
| H_cv_select | hwe_r2_b0.5 | 6 |
| H_cv_select | rbf_g1 | 4 |
| H_cv_select | zz_r1_b0.5 | 4 |
| H_cv_select | bsp_r2 | 1 |
| H_cv_select | bsp_r3 | 1 |
| H_cv_select | rbf_g4 | 1 |
| H_cv_select | zz_r2_b0.5 | 1 |
| Q8_cka_select | bsp_b0.25 | 31 |
| Q8_cka_select | bsp_b1 | 19 |
| Q8_cka_select | bsp_r3 | 6 |
| Q8_cka_select | hwe_r2_b0.5 | 4 |
| Q8_cv_select | bsp_b0.25 | 24 |
| Q8_cv_select | hwe_r2_b0.5 | 17 |
| Q8_cv_select | bsp_b1 | 8 |
| Q8_cv_select | zz_r1_b0.5 | 5 |
| Q8_cv_select | bsp_r3 | 2 |
| Q8_cv_select | zz_r2_b0.5 | 2 |
| Q8_cv_select | bsp_r2 | 1 |
| Q8_cv_select | hwe_r2_b1 | 1 |
