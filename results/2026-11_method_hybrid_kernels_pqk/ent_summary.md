# Entangling feature maps at q = 64, 128, 256 (issue #60, follow-up C4)

Fidelity and projected kernels of the ZZ (2 repetitions, linear entanglement) and hardware-efficient (2 and 3 repetitions, open CZ chain) maps by a batched matrix-product-state simulation on GPUs (bond dimension 4 or 8; the discarded weight is stored per run). Balanced SVC, C = 1. The Gram is not rounded. `fid_*_exp` is exp(-g (1 - K)) of the fidelity kernel with g chosen so that its median off-diagonal entry is exp(-1) (positive semi-definite), the footing of the median-distance projected kernel. Tuned choices (`fid_<circuit>_cv`: angle scale; `pqk_*_cv`, `pqk_<circuit>_cvgrid`: gamma and angle scale; `rbf_cv`: width; the CV selection rules) are made by cross-validated AUC. `HEx` is the hybrid set with the exponential-footing fidelity kernels, `HE` the one with the fidelity kernels as run, `C9` the classical set of nine kernels. Contrasts: mean paired difference over seeds, 90 percent bootstrap interval, wins, exact paired sign-flip p (smallest possible 2 / 2^seeds); p_holm is Holm over ALL pooled contrasts of that metric (the full list, with the per-cell contrasts, is in `ent_comparison.csv`).

## Concentration and geometry of the training Gram (mean over seeds; raw = unrounded fidelity)

| model | q | kernel | off_mean | off_std | frac_below_1e-3 | log10_median_raw | frac_raw_below_1e-16 | frac_raw_below_1e-30 | eff_rank | cka | g_rbf_to_k | g_k_to_rbf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 64 | fid_hwe2_b1 | 0.0 | 0.0001 | 0.9999 | -12.6427 | 0.1867 | 0.0001 | 1896.1416 | 0.023 | 0.2329 | 4.2199 |
| medsiglip-448-v2 | 64 | fid_hwe2_rule | 0.0054 | 0.0101 | 0.3021 | -2.6511 | 0.0 | 0.0 | 1791.3031 | 0.0369 | 0.455 | 3.3664 |
| medsiglip-448-v2 | 64 | fid_hwe3_b1 | 0.0 | 0.0 | 1.0 | -18.25 | 0.7266 | 0.0036 | 1896.1498 | 0.023 | 0.2294 | 4.2202 |
| medsiglip-448-v2 | 64 | fid_hwe3_rule | 0.0002 | 0.0015 | 0.9588 | -5.0834 | 0.0001 | 0.0 | 1892.3538 | 0.0248 | 0.2805 | 4.1571 |
| medsiglip-448-v2 | 64 | fid_zz2_b0.5 | 0.0 | 0.0 | 1.0 | -20.4426 | 0.9509 | 0.0 | 1896.15 | 0.023 | 0.2293 | 4.2202 |
| medsiglip-448-v2 | 64 | fid_zz2_rule | 0.0 | 0.0 | 1.0 | -20.4426 | 0.9509 | 0.0 | 1896.15 | 0.023 | 0.2293 | 4.2202 |
| medsiglip-448-v2 | 64 | fidexp_hwe2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2671 | 0.023 | 1.7279 | 1.4501 |
| medsiglip-448-v2 | 64 | fidexp_hwe2_rule | 0.3691 | 0.0039 | 0.0 | nan | nan | nan | 222.7785 | 0.032 | 1.7265 | 1.3617 |
| medsiglip-448-v2 | 64 | fidexp_hwe3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7279 | 1.4502 |
| medsiglip-448-v2 | 64 | fidexp_hwe3_rule | 0.368 | 0.0006 | 0.0 | nan | nan | nan | 227.0409 | 0.0241 | 1.728 | 1.4408 |
| medsiglip-448-v2 | 64 | fidexp_zz2_b0.5 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7279 | 1.4502 |
| medsiglip-448-v2 | 64 | fidexp_zz2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7279 | 1.4502 |
| medsiglip-448-v2 | 64 | pqk_hwe2_b1 | 0.3722 | 0.0552 | 0.0 | nan | nan | nan | 100.8457 | 0.0379 | 1.5918 | 1.0292 |
| medsiglip-448-v2 | 64 | pqk_hwe2_rule | 0.3728 | 0.0746 | 0.0 | nan | nan | nan | 87.3039 | 0.0445 | 1.4995 | 0.8777 |
| medsiglip-448-v2 | 64 | pqk_hwe3_b1 | 0.3709 | 0.0451 | 0.0 | nan | nan | nan | 107.3853 | 0.0304 | 1.6749 | 1.1784 |
| medsiglip-448-v2 | 64 | pqk_hwe3_rule | 0.3728 | 0.0678 | 0.0 | nan | nan | nan | 92.1241 | 0.0432 | 1.5278 | 0.9154 |
| medsiglip-448-v2 | 64 | pqk_zz2_b0.5 | 0.3702 | 0.0632 | 0.0 | nan | nan | nan | 103.1884 | 0.0188 | 1.7014 | 1.191 |
| medsiglip-448-v2 | 64 | pqk_zz2_rule | 0.3702 | 0.0632 | 0.0 | nan | nan | nan | 103.1884 | 0.0188 | 1.7014 | 1.191 |
| medsiglip-448-v2 | 64 | rbf_g1 | 0.1781 | 0.0714 | 0.0 | nan | nan | nan | 364.9937 | 0.0491 | nan | nan |
| medsiglip-448-v2 | 128 | fid_hwe2_b1 | 0.0 | 0.0 | 1.0 | -23.2276 | 0.9156 | 0.1485 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fid_hwe2_rule | 0.0081 | 0.01 | 0.1279 | -2.3188 | 0.0 | 0.0 | 1800.7881 | 0.0337 | 0.4612 | 3.1602 |
| medsiglip-448-v2 | 128 | fid_hwe3_b1 | 0.0 | 0.0 | 1.0 | -35.0596 | 0.9993 | 0.8004 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fid_hwe3_rule | 0.0003 | 0.0011 | 0.9247 | -4.2294 | 0.0002 | 0.0 | 1894.0089 | 0.0244 | 0.2656 | 4.1896 |
| medsiglip-448-v2 | 128 | fid_zz2_b0.5 | 0.0 | 0.0 | 1.0 | -39.8809 | 1.0 | 0.9856 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fid_zz2_rule | 0.0 | 0.0 | 1.0 | -29.4098 | 0.9969 | 0.4562 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fidexp_hwe2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | fidexp_hwe2_rule | 0.3691 | 0.0038 | 0.0 | nan | nan | nan | 223.5853 | 0.0298 | 1.7776 | 1.2473 |
| medsiglip-448-v2 | 128 | fidexp_hwe3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | fidexp_hwe3_rule | 0.368 | 0.0004 | 0.0 | nan | nan | nan | 227.0613 | 0.0238 | 1.7813 | 1.3172 |
| medsiglip-448-v2 | 128 | fidexp_zz2_b0.5 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | fidexp_zz2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | pqk_hwe2_b1 | 0.3705 | 0.0492 | 0.0 | nan | nan | nan | 129.1395 | 0.0334 | 1.598 | 0.9657 |
| medsiglip-448-v2 | 128 | pqk_hwe2_rule | 0.3691 | 0.0751 | 0.0 | nan | nan | nan | 112.8113 | 0.0391 | 1.4687 | 0.8412 |
| medsiglip-448-v2 | 128 | pqk_hwe3_b1 | 0.37 | 0.036 | 0.0 | nan | nan | nan | 135.2645 | 0.028 | 1.6975 | 1.0713 |
| medsiglip-448-v2 | 128 | pqk_hwe3_rule | 0.3694 | 0.0711 | 0.0 | nan | nan | nan | 115.713 | 0.0387 | 1.4849 | 0.8562 |
| medsiglip-448-v2 | 128 | pqk_zz2_b0.5 | 0.3693 | 0.0493 | 0.0 | nan | nan | nan | 129.5474 | 0.0192 | 1.6937 | 1.0725 |
| medsiglip-448-v2 | 128 | pqk_zz2_rule | 0.3697 | 0.0563 | 0.0 | nan | nan | nan | 118.5472 | 0.0236 | 1.6437 | 1.0205 |
| medsiglip-448-v2 | 128 | rbf_g1 | 0.1829 | 0.0672 | 0.0 | nan | nan | nan | 451.5219 | 0.0426 | nan | nan |
| medsiglip-448-v2 | 256 | fid_hwe2_b1 | 0.0 | 0.0 | 1.0 | -45.4918 | 1.0 | 0.9556 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fid_hwe2_rule | 0.009 | 0.0091 | 0.0813 | -2.2136 | 0.0 | 0.0 | 1821.2833 | 0.03 | 0.4538 | 3.0449 |
| medsiglip-448-v2 | 256 | fid_hwe3_b1 | 0.0 | 0.0 | 1.0 | -69.9721 | 1.0 | 1.0 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fid_hwe3_rule | 0.0004 | 0.0008 | 0.9085 | -3.9787 | 0.0 | 0.0 | 1895.0583 | 0.0239 | 0.2586 | 4.1336 |
| medsiglip-448-v2 | 256 | fid_zz2_b0.5 | 0.0 | 0.0 | 1.0 | -79.6569 | 1.0 | 1.0 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fid_zz2_rule | 0.0 | 0.0 | 1.0 | -33.0877 | 0.9996 | 0.6753 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fidexp_hwe2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | fidexp_hwe2_rule | 0.3689 | 0.0034 | 0.0 | nan | nan | nan | 224.648 | 0.0274 | 1.8281 | 1.1829 |
| medsiglip-448-v2 | 256 | fidexp_hwe3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | fidexp_hwe3_rule | 0.368 | 0.0003 | 0.0 | nan | nan | nan | 227.1018 | 0.0235 | 1.8332 | 1.2423 |
| medsiglip-448-v2 | 256 | fidexp_zz2_b0.5 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | fidexp_zz2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | pqk_hwe2_b1 | 0.3696 | 0.044 | 0.0 | nan | nan | nan | 157.8206 | 0.0303 | 1.6296 | 0.9325 |
| medsiglip-448-v2 | 256 | pqk_hwe2_rule | 0.3672 | 0.0732 | 0.0 | nan | nan | nan | 141.1528 | 0.0344 | 1.4782 | 0.8184 |
| medsiglip-448-v2 | 256 | pqk_hwe3_b1 | 0.3697 | 0.029 | 0.0 | nan | nan | nan | 162.8586 | 0.0266 | 1.7381 | 1.0222 |
| medsiglip-448-v2 | 256 | pqk_hwe3_rule | 0.3675 | 0.071 | 0.0 | nan | nan | nan | 142.6916 | 0.0343 | 1.4867 | 0.8255 |
| medsiglip-448-v2 | 256 | pqk_zz2_b0.5 | 0.3688 | 0.0395 | 0.0 | nan | nan | nan | 155.6256 | 0.0203 | 1.7153 | 1.0126 |
| medsiglip-448-v2 | 256 | pqk_zz2_rule | 0.3691 | 0.051 | 0.0 | nan | nan | nan | 133.9747 | 0.0245 | 1.6322 | 0.9645 |
| medsiglip-448-v2 | 256 | rbf_g1 | 0.1782 | 0.0623 | 0.0 | nan | nan | nan | 560.9231 | 0.0371 | nan | nan |
| rad-dino | 64 | fid_hwe2_b1 | 0.0 | 0.0006 | 0.9999 | -11.5109 | 0.1008 | 0.0 | 1895.4424 | 0.023 | 0.2876 | 4.7961 |
| rad-dino | 64 | fid_hwe2_rule | 0.0071 | 0.01 | 0.1725 | -2.418 | 0.0001 | 0.0 | 1777.5585 | 0.0313 | 0.4372 | 3.6821 |
| rad-dino | 64 | fid_hwe3_b1 | 0.0 | 0.0003 | 1.0 | -17.0765 | 0.6187 | 0.0013 | 1895.86 | 0.023 | 0.2601 | 4.7963 |
| rad-dino | 64 | fid_hwe3_rule | 0.0003 | 0.0016 | 0.9425 | -4.5599 | 0.0011 | 0.0 | 1891.5782 | 0.024 | 0.3301 | 4.72 |
| rad-dino | 64 | fid_zz2_b0.5 | 0.0 | 0.0001 | 1.0 | -19.9162 | 0.9339 | 0.0 | 1896.0908 | 0.023 | 0.2317 | 4.7963 |
| rad-dino | 64 | fid_zz2_rule | 0.0 | 0.0001 | 1.0 | -19.9162 | 0.9339 | 0.0 | 1896.0908 | 0.023 | 0.2317 | 4.7963 |
| rad-dino | 64 | fidexp_hwe2_b1 | 0.3679 | 0.0003 | 0.0 | nan | nan | nan | 227.2352 | 0.023 | 1.5204 | 1.2165 |
| rad-dino | 64 | fidexp_hwe2_rule | 0.3691 | 0.0038 | 0.0 | nan | nan | nan | 222.593 | 0.0284 | 1.5183 | 1.1713 |
| rad-dino | 64 | fidexp_hwe3_b1 | 0.3679 | 0.0001 | 0.0 | nan | nan | nan | 227.255 | 0.023 | 1.5203 | 1.2167 |
| rad-dino | 64 | fidexp_hwe3_rule | 0.368 | 0.0007 | 0.0 | nan | nan | nan | 226.9634 | 0.0236 | 1.5206 | 1.2123 |
| rad-dino | 64 | fidexp_zz2_b0.5 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2637 | 0.023 | 1.5203 | 1.2168 |
| rad-dino | 64 | fidexp_zz2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2637 | 0.023 | 1.5203 | 1.2168 |
| rad-dino | 64 | pqk_hwe2_b1 | 0.3713 | 0.0528 | 0.0 | nan | nan | nan | 101.401 | 0.0296 | 1.3862 | 0.9542 |
| rad-dino | 64 | pqk_hwe2_rule | 0.3707 | 0.0708 | 0.0 | nan | nan | nan | 88.7478 | 0.0335 | 1.2843 | 0.8616 |
| rad-dino | 64 | pqk_hwe3_b1 | 0.3705 | 0.0451 | 0.0 | nan | nan | nan | 107.1246 | 0.0236 | 1.4727 | 1.0466 |
| rad-dino | 64 | pqk_hwe3_rule | 0.3712 | 0.0643 | 0.0 | nan | nan | nan | 93.3084 | 0.0328 | 1.3142 | 0.8888 |
| rad-dino | 64 | pqk_zz2_b0.5 | 0.3699 | 0.0612 | 0.0 | nan | nan | nan | 103.1712 | 0.0189 | 1.5157 | 1.0966 |
| rad-dino | 64 | pqk_zz2_rule | 0.3699 | 0.0612 | 0.0 | nan | nan | nan | 103.1712 | 0.0189 | 1.5157 | 1.0966 |
| rad-dino | 64 | rbf_g1 | 0.2353 | 0.0732 | 0.0 | nan | nan | nan | 233.4237 | 0.0356 | nan | nan |
| rad-dino | 128 | fid_hwe2_b1 | 0.0 | 0.0001 | 1.0 | -22.5529 | 0.9321 | 0.0933 | 1896.0656 | 0.023 | 0.2357 | 4.6284 |
| rad-dino | 128 | fid_hwe2_rule | 0.0077 | 0.0079 | 0.0806 | -2.2688 | 0.0 | 0.0 | 1817.6482 | 0.0287 | 0.411 | 3.4898 |
| rad-dino | 128 | fid_hwe3_b1 | 0.0 | 0.0 | 1.0 | -34.1088 | 0.9997 | 0.7795 | 1896.0975 | 0.023 | 0.23 | 4.6284 |
| rad-dino | 128 | fid_hwe3_rule | 0.0003 | 0.0011 | 0.9482 | -4.1276 | 0.0007 | 0.0 | 1894.0559 | 0.0236 | 0.3073 | 4.5603 |
| rad-dino | 128 | fid_zz2_b0.5 | 0.0 | 0.0 | 1.0 | -39.6208 | 1.0 | 0.9909 | 1896.1 | 0.023 | 0.2291 | 4.6284 |
| rad-dino | 128 | fid_zz2_rule | 0.0 | 0.0 | 1.0 | -28.9919 | 0.9986 | 0.4153 | 1896.099 | 0.023 | 0.2296 | 4.6284 |
| rad-dino | 128 | fidexp_hwe2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2629 | 0.023 | 1.5584 | 1.1458 |
| rad-dino | 128 | fidexp_hwe2_rule | 0.3687 | 0.003 | 0.0 | nan | nan | nan | 224.586 | 0.0266 | 1.5547 | 1.1089 |
| rad-dino | 128 | fidexp_hwe3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2639 | 0.023 | 1.5584 | 1.1458 |
| rad-dino | 128 | fidexp_hwe3_rule | 0.3679 | 0.0005 | 0.0 | nan | nan | nan | 227.089 | 0.0233 | 1.5585 | 1.1429 |
| rad-dino | 128 | fidexp_zz2_b0.5 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.5584 | 1.1459 |
| rad-dino | 128 | fidexp_zz2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.5584 | 1.1459 |
| rad-dino | 128 | pqk_hwe2_b1 | 0.3696 | 0.0427 | 0.0 | nan | nan | nan | 130.7948 | 0.0272 | 1.4181 | 0.9191 |
| rad-dino | 128 | pqk_hwe2_rule | 0.3673 | 0.0646 | 0.0 | nan | nan | nan | 115.4306 | 0.0302 | 1.3086 | 0.8259 |
| rad-dino | 128 | pqk_hwe3_b1 | 0.3695 | 0.0335 | 0.0 | nan | nan | nan | 135.9305 | 0.0229 | 1.4992 | 0.9947 |
| rad-dino | 128 | pqk_hwe3_rule | 0.3678 | 0.061 | 0.0 | nan | nan | nan | 118.2683 | 0.03 | 1.3217 | 0.8379 |
| rad-dino | 128 | pqk_zz2_b0.5 | 0.3689 | 0.0457 | 0.0 | nan | nan | nan | 130.5437 | 0.0187 | 1.5063 | 1.0104 |
| rad-dino | 128 | pqk_zz2_rule | 0.369 | 0.0519 | 0.0 | nan | nan | nan | 120.2261 | 0.0202 | 1.4593 | 0.9698 |
| rad-dino | 128 | rbf_g1 | 0.2189 | 0.0614 | 0.0 | nan | nan | nan | 345.8685 | 0.0324 | nan | nan |
| rad-dino | 256 | fid_hwe2_b1 | 0.0 | 0.0 | 1.0 | -46.275 | 1.0 | 0.9815 | 1896.1 | 0.023 | 0.2288 | 4.3647 |
| rad-dino | 256 | fid_hwe2_rule | 0.0073 | 0.0066 | 0.0648 | -2.2599 | 0.0 | 0.0 | 1843.2666 | 0.0263 | 0.4033 | 3.3119 |
| rad-dino | 256 | fid_hwe3_b1 | 0.0 | 0.0 | 1.0 | -70.0838 | 1.0 | 1.0 | 1896.1 | 0.023 | 0.2288 | 4.3647 |
| rad-dino | 256 | fid_hwe3_rule | 0.0002 | 0.0007 | 0.9602 | -4.0616 | 0.0 | 0.0 | 1895.2265 | 0.0233 | 0.2808 | 4.3066 |
| rad-dino | 256 | fid_zz2_b0.5 | 0.0 | 0.0 | 1.0 | -80.0762 | 1.0 | 1.0 | 1896.1 | 0.023 | 0.2288 | 4.3647 |
| rad-dino | 256 | fid_zz2_rule | 0.0 | 0.0 | 1.0 | -33.8159 | 0.9999 | 0.7464 | 1896.1 | 0.023 | 0.2288 | 4.3647 |
| rad-dino | 256 | fidexp_hwe2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | fidexp_hwe2_rule | 0.3685 | 0.0025 | 0.0 | nan | nan | nan | 225.6007 | 0.0251 | 1.6654 | 1.0719 |
| rad-dino | 256 | fidexp_hwe3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | fidexp_hwe3_rule | 0.3679 | 0.0003 | 0.0 | nan | nan | nan | 227.1588 | 0.0232 | 1.6697 | 1.1037 |
| rad-dino | 256 | fidexp_zz2_b0.5 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | fidexp_zz2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | pqk_hwe2_b1 | 0.3691 | 0.0373 | 0.0 | nan | nan | nan | 159.5155 | 0.0252 | 1.5148 | 0.8883 |
| rad-dino | 256 | pqk_hwe2_rule | 0.3663 | 0.0621 | 0.0 | nan | nan | nan | 143.7009 | 0.0272 | 1.3913 | 0.7951 |
| rad-dino | 256 | pqk_hwe3_b1 | 0.3692 | 0.0259 | 0.0 | nan | nan | nan | 163.8627 | 0.0225 | 1.6012 | 0.9593 |
| rad-dino | 256 | pqk_hwe3_rule | 0.3666 | 0.0601 | 0.0 | nan | nan | nan | 145.2182 | 0.0272 | 1.3981 | 0.8009 |
| rad-dino | 256 | pqk_zz2_b0.5 | 0.3685 | 0.0358 | 0.0 | nan | nan | nan | 156.9555 | 0.0194 | 1.5851 | 0.9543 |
| rad-dino | 256 | pqk_zz2_rule | 0.3687 | 0.046 | 0.0 | nan | nan | nan | 135.6431 | 0.0198 | 1.5142 | 0.9102 |
| rad-dino | 256 | rbf_g1 | 0.1936 | 0.0546 | 0.0 | nan | nan | nan | 509.0934 | 0.0295 | nan | nan |

## Where the CV pick of the fidelity angle scale sits (smallest scale of the grid: 0.0078125); a pick at the edge means the tuned kernel is a lower bound on what tuning can reach

| method | model | q | runs | share_at_smallest_scale | median_scale |
|---|---|---|---|---|---|
| fid_hwe2_cv | medsiglip-448-v2 | 64 | 20 | 0.0 | 0.125 |
| fid_hwe2_cv | medsiglip-448-v2 | 128 | 20 | 0.0 | 0.125 |
| fid_hwe2_cv | medsiglip-448-v2 | 256 | 20 | 0.0 | 0.062 |
| fid_hwe2_cv | rad-dino | 64 | 20 | 0.0 | 0.25 |
| fid_hwe2_cv | rad-dino | 128 | 20 | 0.0 | 0.125 |
| fid_hwe2_cv | rad-dino | 256 | 20 | 0.0 | 0.125 |
| fid_hwe3_cv | medsiglip-448-v2 | 64 | 20 | 0.0 | 0.125 |
| fid_hwe3_cv | medsiglip-448-v2 | 128 | 20 | 0.0 | 0.125 |
| fid_hwe3_cv | medsiglip-448-v2 | 256 | 20 | 0.0 | 0.062 |
| fid_hwe3_cv | rad-dino | 64 | 20 | 0.0 | 0.125 |
| fid_hwe3_cv | rad-dino | 128 | 20 | 0.0 | 0.125 |
| fid_hwe3_cv | rad-dino | 256 | 20 | 0.0 | 0.062 |
| fid_zz2_cv | medsiglip-448-v2 | 64 | 20 | 0.0 | 0.031 |
| fid_zz2_cv | medsiglip-448-v2 | 128 | 20 | 0.0 | 0.031 |
| fid_zz2_cv | medsiglip-448-v2 | 256 | 20 | 0.0 | 0.031 |
| fid_zz2_cv | rad-dino | 64 | 20 | 0.0 | 0.062 |
| fid_zz2_cv | rad-dino | 128 | 20 | 0.0 | 0.062 |
| fid_zz2_cv | rad-dino | 256 | 20 | 0.0 | 0.031 |

## Key contrasts on AUC, pooled over q = 64, 128, 256 (per-seed mean of the three cells)

| method | minus | encoder | seeds | mean delta | 90% CI | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| HE_avg | bar of each cell | medsiglip-448-v2 | 20 | -0.0021 | [-0.0040, -0.0003] | 7/20 | 0.0757 | 1.0000 |
| HE_cka_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0040 | [-0.0059, -0.0022] | 3/20 | 0.0020 | 0.1451 |
| HE_cv_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0039 | [-0.0056, -0.0022] | 3/20 | 0.0009 | 0.0736 |
| HEx_avg | bar of each cell | medsiglip-448-v2 | 20 | -0.0023 | [-0.0040, -0.0007] | 8/20 | 0.0334 | 1.0000 |
| HEx_cka_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0040 | [-0.0059, -0.0021] | 3/20 | 0.0020 | 0.1451 |
| HEx_cv_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0039 | [-0.0057, -0.0022] | 3/20 | 0.0009 | 0.0736 |
| fid_hwe2_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.1551 | [-0.1647, -0.1455] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.1605 | [-0.1697, -0.1514] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0029 | [-0.0044, -0.0015] | 6/20 | 0.0040 | 0.2747 |
| fid_hwe2_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.0127 | [-0.0172, -0.0085] | 4/20 | 0.0001 | 0.0104 |
| fid_hwe2_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.0367 | [-0.0442, -0.0296] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.1933 | [-0.2048, -0.1819] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.1971 | [-0.2081, -0.1858] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0039 | [-0.0057, -0.0023] | 2/20 | 0.0003 | 0.0247 |
| fid_hwe3_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.0521 | [-0.0600, -0.0448] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.0716 | [-0.0817, -0.0620] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5 | bar of each cell | medsiglip-448-v2 | 20 | -0.2229 | [-0.2341, -0.2114] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.2231 | [-0.2342, -0.2116] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0089 | [-0.0142, -0.0036] | 5/20 | 0.0152 | 0.9253 |
| fid_zz2_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.1838 | [-0.1933, -0.1744] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.1981 | [-0.2069, -0.1896] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0214 | [-0.0276, -0.0148] | 3/20 | 0.0001 | 0.0109 |
| pqk_hwe2_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0230 | [-0.0292, -0.0168] | 2/20 | 0.0000 | 0.0034 |
| pqk_hwe2_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0038 | [-0.0053, -0.0024] | 3/20 | 0.0003 | 0.0235 |
| pqk_hwe2_rule_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0043 | [-0.0058, -0.0028] | 3/20 | 0.0003 | 0.0250 |
| pqk_hwe2_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0028 | [-0.0044, -0.0012] | 4/20 | 0.0134 | 0.8319 |
| pqk_hwe3_b1_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0503 | [-0.0598, -0.0407] | 1/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0558 | [-0.0650, -0.0461] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0036 | [-0.0050, -0.0023] | 3/20 | 0.0003 | 0.0264 |
| pqk_hwe3_rule_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0050 | [-0.0067, -0.0032] | 3/20 | 0.0005 | 0.0432 |
| pqk_hwe3_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0044 | [-0.0067, -0.0021] | 5/20 | 0.0058 | 0.3917 |
| pqk_zz2_b0.5_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.1076 | [-0.1187, -0.0954] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | bar of each cell | medsiglip-448-v2 | 20 | -0.1155 | [-0.1275, -0.1033] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0203 | [-0.0275, -0.0131] | 1/20 | 0.0003 | 0.0247 |
| pqk_zz2_rule_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0734 | [-0.0843, -0.0631] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0764 | [-0.0874, -0.0655] | 0/20 | 0.0000 | 0.0004 |
| HE_avg | bar of each cell | rad-dino | 20 | -0.0012 | [-0.0028, +0.0004] | 10/20 | 0.2607 | 1.0000 |
| HE_cka_select | bar of each cell | rad-dino | 20 | -0.0009 | [-0.0022, +0.0005] | 9/20 | 0.3102 | 1.0000 |
| HE_cv_select | bar of each cell | rad-dino | 20 | -0.0017 | [-0.0025, -0.0008] | 3/20 | 0.0074 | 0.4821 |
| HEx_avg | bar of each cell | rad-dino | 20 | -0.0012 | [-0.0028, +0.0004] | 10/20 | 0.2598 | 1.0000 |
| HEx_cka_select | bar of each cell | rad-dino | 20 | -0.0008 | [-0.0021, +0.0006] | 9/20 | 0.3689 | 1.0000 |
| HEx_cv_select | bar of each cell | rad-dino | 20 | -0.0017 | [-0.0025, -0.0008] | 3/20 | 0.0074 | 0.4821 |
| fid_hwe2_b1 | bar of each cell | rad-dino | 20 | -0.1562 | [-0.1637, -0.1489] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_b1_exp | bar of each cell | rad-dino | 20 | -0.1621 | [-0.1698, -0.1547] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | bar of each cell | rad-dino | 20 | -0.0024 | [-0.0034, -0.0015] | 3/20 | 0.0005 | 0.0449 |
| fid_hwe2_rule | bar of each cell | rad-dino | 20 | -0.0085 | [-0.0124, -0.0045] | 3/20 | 0.0027 | 0.1885 |
| fid_hwe2_rule_exp | bar of each cell | rad-dino | 20 | -0.0258 | [-0.0310, -0.0208] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1 | bar of each cell | rad-dino | 20 | -0.1880 | [-0.1985, -0.1780] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | bar of each cell | rad-dino | 20 | -0.1955 | [-0.2054, -0.1857] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | bar of each cell | rad-dino | 20 | -0.0020 | [-0.0030, -0.0010] | 4/20 | 0.0038 | 0.2622 |
| fid_hwe3_rule | bar of each cell | rad-dino | 20 | -0.0380 | [-0.0450, -0.0314] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_rule_exp | bar of each cell | rad-dino | 20 | -0.0491 | [-0.0565, -0.0425] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5 | bar of each cell | rad-dino | 20 | -0.2216 | [-0.2322, -0.2119] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | bar of each cell | rad-dino | 20 | -0.2224 | [-0.2320, -0.2130] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | bar of each cell | rad-dino | 20 | -0.0144 | [-0.0191, -0.0096] | 1/20 | 0.0001 | 0.0110 |
| fid_zz2_rule | bar of each cell | rad-dino | 20 | -0.1757 | [-0.1876, -0.1646] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_rule_exp | bar of each cell | rad-dino | 20 | -0.1955 | [-0.2079, -0.1842] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | bar of each cell | rad-dino | 20 | -0.0139 | [-0.0170, -0.0105] | 1/20 | 0.0000 | 0.0021 |
| pqk_hwe2_b1_med | bar of each cell | rad-dino | 20 | -0.0158 | [-0.0189, -0.0125] | 1/20 | 0.0000 | 0.0008 |
| pqk_hwe2_cvgrid | bar of each cell | rad-dino | 20 | -0.0019 | [-0.0029, -0.0009] | 5/20 | 0.0073 | 0.4821 |
| pqk_hwe2_rule_cv | bar of each cell | rad-dino | 20 | -0.0023 | [-0.0033, -0.0013] | 5/20 | 0.0011 | 0.0848 |
| pqk_hwe2_rule_med | bar of each cell | rad-dino | 20 | -0.0010 | [-0.0020, +0.0002] | 6/20 | 0.1643 | 1.0000 |
| pqk_hwe3_b1_cv | bar of each cell | rad-dino | 20 | -0.0423 | [-0.0483, -0.0361] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | bar of each cell | rad-dino | 20 | -0.0500 | [-0.0562, -0.0438] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | bar of each cell | rad-dino | 20 | -0.0017 | [-0.0027, -0.0007] | 5/20 | 0.0166 | 0.9970 |
| pqk_hwe3_rule_cv | bar of each cell | rad-dino | 20 | -0.0033 | [-0.0045, -0.0020] | 3/20 | 0.0006 | 0.0470 |
| pqk_hwe3_rule_med | bar of each cell | rad-dino | 20 | -0.0017 | [-0.0029, -0.0004] | 6/20 | 0.0502 | 1.0000 |
| pqk_zz2_b0.5_cv | bar of each cell | rad-dino | 20 | -0.0981 | [-0.1069, -0.0900] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | bar of each cell | rad-dino | 20 | -0.0973 | [-0.1049, -0.0896] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | bar of each cell | rad-dino | 20 | -0.0256 | [-0.0325, -0.0186] | 1/20 | 0.0000 | 0.0017 |
| pqk_zz2_rule_cv | bar of each cell | rad-dino | 20 | -0.0694 | [-0.0779, -0.0614] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | bar of each cell | rad-dino | 20 | -0.0703 | [-0.0787, -0.0627] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0185 | [-0.0252, -0.0115] | 3/20 | 0.0006 | 0.0485 |
| pqk_hwe2_b1_med | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0201 | [-0.0270, -0.0131] | 2/20 | 0.0002 | 0.0187 |
| pqk_hwe2_cvgrid | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0009 | [-0.0017, -0.0001] | 8/20 | 0.0800 | 1.0000 |
| pqk_hwe2_rule_cv | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0014 | [-0.0027, -0.0002] | 6/20 | 0.0870 | 1.0000 |
| pqk_hwe2_rule_med | fid_hwe2_cv | medsiglip-448-v2 | 20 | +0.0000 | [-0.0023, +0.0025] | 9/20 | 0.9853 | 1.0000 |
| pqk_hwe3_b1_cv | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0464 | [-0.0560, -0.0367] | 2/20 | 0.0000 | 0.0008 |
| pqk_hwe3_b1_med | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0519 | [-0.0611, -0.0424] | 1/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | fid_hwe3_cv | medsiglip-448-v2 | 20 | +0.0002 | [-0.0010, +0.0015] | 11/20 | 0.7563 | 1.0000 |
| pqk_hwe3_rule_cv | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0011 | [-0.0034, +0.0011] | 8/20 | 0.4247 | 1.0000 |
| pqk_hwe3_rule_med | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0006 | [-0.0037, +0.0026] | 9/20 | 0.7682 | 1.0000 |
| pqk_zz2_b0.5_cv | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0987 | [-0.1101, -0.0869] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.1066 | [-0.1179, -0.0954] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0114 | [-0.0148, -0.0083] | 1/20 | 0.0000 | 0.0006 |
| pqk_zz2_rule_cv | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0645 | [-0.0724, -0.0565] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0675 | [-0.0758, -0.0591] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | fid_hwe2_cv | rad-dino | 20 | -0.0114 | [-0.0149, -0.0077] | 2/20 | 0.0001 | 0.0126 |
| pqk_hwe2_b1_med | fid_hwe2_cv | rad-dino | 20 | -0.0133 | [-0.0170, -0.0097] | 1/20 | 0.0000 | 0.0023 |
| pqk_hwe2_cvgrid | fid_hwe2_cv | rad-dino | 20 | +0.0005 | [-0.0005, +0.0017] | 10/20 | 0.4654 | 1.0000 |
| pqk_hwe2_rule_cv | fid_hwe2_cv | rad-dino | 20 | +0.0001 | [-0.0012, +0.0015] | 9/20 | 0.8865 | 1.0000 |
| pqk_hwe2_rule_med | fid_hwe2_cv | rad-dino | 20 | +0.0015 | [-0.0001, +0.0032] | 11/20 | 0.1614 | 1.0000 |
| pqk_hwe3_b1_cv | fid_hwe3_cv | rad-dino | 20 | -0.0403 | [-0.0466, -0.0339] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_cv | rad-dino | 20 | -0.0480 | [-0.0542, -0.0413] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | fid_hwe3_cv | rad-dino | 20 | +0.0003 | [-0.0008, +0.0014] | 12/20 | 0.6422 | 1.0000 |
| pqk_hwe3_rule_cv | fid_hwe3_cv | rad-dino | 20 | -0.0012 | [-0.0027, +0.0002] | 9/20 | 0.1828 | 1.0000 |
| pqk_hwe3_rule_med | fid_hwe3_cv | rad-dino | 20 | +0.0004 | [-0.0013, +0.0019] | 12/20 | 0.7184 | 1.0000 |
| pqk_zz2_b0.5_cv | fid_zz2_cv | rad-dino | 20 | -0.0838 | [-0.0925, -0.0752] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_cv | rad-dino | 20 | -0.0830 | [-0.0913, -0.0746] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | fid_zz2_cv | rad-dino | 20 | -0.0112 | [-0.0150, -0.0079] | 1/20 | 0.0000 | 0.0016 |
| pqk_zz2_rule_cv | fid_zz2_cv | rad-dino | 20 | -0.0550 | [-0.0620, -0.0482] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_cv | rad-dino | 20 | -0.0560 | [-0.0632, -0.0491] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | fid_hwe2_b1_exp | medsiglip-448-v2 | 20 | +0.1375 | [+0.1270, +0.1478] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe2_rule_med | fid_hwe2_rule_exp | medsiglip-448-v2 | 20 | +0.0339 | [+0.0268, +0.0415] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_b1_exp | medsiglip-448-v2 | 20 | +0.1414 | [+0.1280, +0.1546] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_rule_med | fid_hwe3_rule_exp | medsiglip-448-v2 | 20 | +0.0672 | [+0.0579, +0.0771] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_b0.5_exp | medsiglip-448-v2 | 20 | +0.1076 | [+0.0963, +0.1187] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_rule_exp | medsiglip-448-v2 | 20 | +0.1217 | [+0.1108, +0.1321] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | fid_hwe2_b1_exp | rad-dino | 20 | +0.1463 | [+0.1382, +0.1545] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe2_rule_med | fid_hwe2_rule_exp | rad-dino | 20 | +0.0248 | [+0.0196, +0.0305] | 19/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_b1_exp | rad-dino | 20 | +0.1455 | [+0.1352, +0.1563] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_rule_med | fid_hwe3_rule_exp | rad-dino | 20 | +0.0475 | [+0.0405, +0.0548] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_b0.5_exp | rad-dino | 20 | +0.1251 | [+0.1138, +0.1361] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_rule_exp | rad-dino | 20 | +0.1252 | [+0.1120, +0.1385] | 20/20 | 0.0000 | 0.0004 |
| HE_avg | C9_avg | medsiglip-448-v2 | 20 | -0.0021 | [-0.0039, -0.0004] | 7/20 | 0.0757 | 1.0000 |
| HE_cka_select | C9_cka_select | medsiglip-448-v2 | 20 | +0.0017 | [+0.0005, +0.0031] | 10/20 | 0.0342 | 1.0000 |
| HE_cv_select | C9_cv_select | medsiglip-448-v2 | 20 | -0.0016 | [-0.0040, +0.0007] | 7/20 | 0.3133 | 1.0000 |
| HEx_avg | C9_avg | medsiglip-448-v2 | 20 | -0.0023 | [-0.0040, -0.0007] | 8/20 | 0.0334 | 1.0000 |
| HEx_cka_select | C9_cka_select | medsiglip-448-v2 | 20 | +0.0017 | [+0.0005, +0.0031] | 10/20 | 0.0342 | 1.0000 |
| HEx_cv_select | C9_cv_select | medsiglip-448-v2 | 20 | -0.0016 | [-0.0039, +0.0007] | 7/20 | 0.3133 | 1.0000 |
| HE_avg | C9_avg | rad-dino | 20 | -0.0012 | [-0.0029, +0.0004] | 10/20 | 0.2607 | 1.0000 |
| HE_cka_select | C9_cka_select | rad-dino | 20 | +0.0021 | [+0.0003, +0.0037] | 12/20 | 0.0623 | 1.0000 |
| HE_cv_select | C9_cv_select | rad-dino | 20 | +0.0011 | [-0.0006, +0.0030] | 10/20 | 0.3765 | 1.0000 |
| HEx_avg | C9_avg | rad-dino | 20 | -0.0012 | [-0.0029, +0.0004] | 10/20 | 0.2598 | 1.0000 |
| HEx_cka_select | C9_cka_select | rad-dino | 20 | +0.0022 | [+0.0005, +0.0039] | 13/20 | 0.0487 | 1.0000 |
| HEx_cv_select | C9_cv_select | rad-dino | 20 | +0.0011 | [-0.0006, +0.0030] | 10/20 | 0.3765 | 1.0000 |
| fid_hwe2_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.1569 | [-0.1667, -0.1477] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | rbf_cv | medsiglip-448-v2 | 20 | +0.0007 | [-0.0002, +0.0017] | 11/20 | 0.2417 | 1.0000 |
| fid_hwe2_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.0331 | [-0.0404, -0.0264] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.1936 | [-0.2052, -0.1818] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0003 | [-0.0017, +0.0010] | 11/20 | 0.7451 | 1.0000 |
| fid_hwe3_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.0681 | [-0.0776, -0.0590] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.2195 | [-0.2308, -0.2080] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0053 | [-0.0111, +0.0005] | 8/20 | 0.1575 | 1.0000 |
| fid_zz2_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.1946 | [-0.2035, -0.1857] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0178 | [-0.0243, -0.0111] | 3/20 | 0.0006 | 0.0468 |
| pqk_hwe2_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0194 | [-0.0261, -0.0125] | 2/20 | 0.0002 | 0.0202 |
| pqk_hwe2_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0002 | [-0.0013, +0.0008] | 10/20 | 0.7490 | 1.0000 |
| pqk_hwe2_rule_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0007 | [-0.0021, +0.0008] | 8/20 | 0.4418 | 1.0000 |
| pqk_hwe2_rule_med | rbf_cv | medsiglip-448-v2 | 20 | +0.0007 | [-0.0018, +0.0032] | 9/20 | 0.6396 | 1.0000 |
| pqk_hwe3_b1_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0467 | [-0.0562, -0.0372] | 2/20 | 0.0000 | 0.0008 |
| pqk_hwe3_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0522 | [-0.0619, -0.0425] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0000 | [-0.0011, +0.0010] | 10/20 | 0.9416 | 1.0000 |
| pqk_hwe3_rule_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0014 | [-0.0035, +0.0006] | 7/20 | 0.2853 | 1.0000 |
| pqk_hwe3_rule_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0009 | [-0.0038, +0.0021] | 7/20 | 0.6462 | 1.0000 |
| pqk_zz2_b0.5_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.1040 | [-0.1152, -0.0921] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | rbf_cv | medsiglip-448-v2 | 20 | -0.1119 | [-0.1237, -0.1001] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0167 | [-0.0243, -0.0089] | 2/20 | 0.0023 | 0.1639 |
| pqk_zz2_rule_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0698 | [-0.0806, -0.0593] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0728 | [-0.0843, -0.0615] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_b1_exp | rbf_cv | rad-dino | 20 | -0.1607 | [-0.1688, -0.1531] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | rbf_cv | rad-dino | 20 | -0.0011 | [-0.0021, -0.0001] | 7/20 | 0.0877 | 1.0000 |
| fid_hwe2_rule_exp | rbf_cv | rad-dino | 20 | -0.0244 | [-0.0297, -0.0193] | 1/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | rbf_cv | rad-dino | 20 | -0.1942 | [-0.2039, -0.1840] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | rbf_cv | rad-dino | 20 | -0.0007 | [-0.0015, +0.0002] | 8/20 | 0.2304 | 1.0000 |
| fid_hwe3_rule_exp | rbf_cv | rad-dino | 20 | -0.0478 | [-0.0553, -0.0406] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | rbf_cv | rad-dino | 20 | -0.2210 | [-0.2314, -0.2113] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | rbf_cv | rad-dino | 20 | -0.0130 | [-0.0177, -0.0083] | 2/20 | 0.0002 | 0.0149 |
| fid_zz2_rule_exp | rbf_cv | rad-dino | 20 | -0.1941 | [-0.2071, -0.1827] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | rbf_cv | rad-dino | 20 | -0.0125 | [-0.0159, -0.0090] | 2/20 | 0.0000 | 0.0046 |
| pqk_hwe2_b1_med | rbf_cv | rad-dino | 20 | -0.0144 | [-0.0177, -0.0110] | 1/20 | 0.0000 | 0.0012 |
| pqk_hwe2_cvgrid | rbf_cv | rad-dino | 20 | -0.0005 | [-0.0014, +0.0003] | 8/20 | 0.2915 | 1.0000 |
| pqk_hwe2_rule_cv | rbf_cv | rad-dino | 20 | -0.0010 | [-0.0019, -0.0001] | 8/20 | 0.1125 | 1.0000 |
| pqk_hwe2_rule_med | rbf_cv | rad-dino | 20 | +0.0004 | [-0.0009, +0.0016] | 12/20 | 0.6253 | 1.0000 |
| pqk_hwe3_b1_cv | rbf_cv | rad-dino | 20 | -0.0409 | [-0.0471, -0.0348] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | rbf_cv | rad-dino | 20 | -0.0486 | [-0.0550, -0.0422] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | rbf_cv | rad-dino | 20 | -0.0003 | [-0.0013, +0.0006] | 10/20 | 0.5891 | 1.0000 |
| pqk_hwe3_rule_cv | rbf_cv | rad-dino | 20 | -0.0019 | [-0.0032, -0.0005] | 8/20 | 0.0395 | 1.0000 |
| pqk_hwe3_rule_med | rbf_cv | rad-dino | 20 | -0.0003 | [-0.0019, +0.0011] | 11/20 | 0.7615 | 1.0000 |
| pqk_zz2_b0.5_cv | rbf_cv | rad-dino | 20 | -0.0968 | [-0.1054, -0.0884] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | rbf_cv | rad-dino | 20 | -0.0960 | [-0.1039, -0.0880] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | rbf_cv | rad-dino | 20 | -0.0242 | [-0.0316, -0.0176] | 1/20 | 0.0000 | 0.0016 |
| pqk_zz2_rule_cv | rbf_cv | rad-dino | 20 | -0.0680 | [-0.0767, -0.0595] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | rbf_cv | rad-dino | 20 | -0.0690 | [-0.0773, -0.0612] | 0/20 | 0.0000 | 0.0004 |

## Key contrasts on F1 at the default threshold, pooled over q = 64, 128, 256 (per-seed mean of the three cells)

| method | minus | encoder | seeds | mean delta | 90% CI | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| HE_avg | bar of each cell | medsiglip-448-v2 | 20 | -0.0236 | [-0.0343, -0.0132] | 2/20 | 0.0018 | 0.1365 |
| HE_cka_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0135 | [-0.0227, -0.0042] | 6/20 | 0.0294 | 1.0000 |
| HE_cv_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0080 | [-0.0151, -0.0015] | 7/20 | 0.0692 | 1.0000 |
| HEx_avg | bar of each cell | medsiglip-448-v2 | 20 | -0.0161 | [-0.0248, -0.0074] | 7/20 | 0.0080 | 0.5056 |
| HEx_cka_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0135 | [-0.0227, -0.0043] | 6/20 | 0.0294 | 1.0000 |
| HEx_cv_select | bar of each cell | medsiglip-448-v2 | 20 | -0.0080 | [-0.0151, -0.0017] | 7/20 | 0.0692 | 1.0000 |
| fid_hwe2_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5757, -0.5502] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5757, -0.5502] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0066 | [-0.0122, -0.0012] | 7/20 | 0.0743 | 1.0000 |
| fid_hwe2_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.1691 | [-0.1939, -0.1439] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.1918 | [-0.2146, -0.1692] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5758, -0.5508] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5761, -0.5506] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0124 | [-0.0200, -0.0055] | 5/20 | 0.0063 | 0.4154 |
| fid_hwe3_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.4503 | [-0.4662, -0.4342] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5285 | [-0.5434, -0.5141] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5 | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5758, -0.5501] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5757, -0.5501] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0095 | [-0.0206, +0.0012] | 8/20 | 0.1807 | 1.0000 |
| fid_zz2_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5761, -0.5505] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5633 | [-0.5759, -0.5500] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0866 | [-0.1124, -0.0609] | 1/20 | 0.0000 | 0.0014 |
| pqk_hwe2_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0203 | [-0.0287, -0.0119] | 3/20 | 0.0013 | 0.0951 |
| pqk_hwe2_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0140 | [-0.0237, -0.0059] | 5/20 | 0.0044 | 0.2975 |
| pqk_hwe2_rule_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0142 | [-0.0240, -0.0053] | 7/20 | 0.0119 | 0.6761 |
| pqk_hwe2_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0019 | [-0.0070, +0.0029] | 10/20 | 0.5399 | 1.0000 |
| pqk_hwe3_b1_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.1998 | [-0.2199, -0.1802] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0530 | [-0.0648, -0.0409] | 1/20 | 0.0000 | 0.0013 |
| pqk_hwe3_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0130 | [-0.0228, -0.0047] | 5/20 | 0.0108 | 0.6391 |
| pqk_hwe3_rule_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0155 | [-0.0263, -0.0060] | 6/20 | 0.0161 | 0.8682 |
| pqk_hwe3_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0019 | [-0.0072, +0.0034] | 8/20 | 0.5675 | 1.0000 |
| pqk_zz2_b0.5_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.2081 | [-0.2403, -0.1742] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | bar of each cell | medsiglip-448-v2 | 20 | -0.1063 | [-0.1205, -0.0915] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0280 | [-0.0412, -0.0149] | 5/20 | 0.0033 | 0.2325 |
| pqk_zz2_rule_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.1043 | [-0.1226, -0.0865] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0656 | [-0.0791, -0.0520] | 0/20 | 0.0000 | 0.0004 |
| HE_avg | bar of each cell | rad-dino | 20 | -0.0176 | [-0.0229, -0.0130] | 1/20 | 0.0000 | 0.0004 |
| HE_cka_select | bar of each cell | rad-dino | 20 | -0.0075 | [-0.0160, -0.0007] | 9/20 | 0.0987 | 1.0000 |
| HE_cv_select | bar of each cell | rad-dino | 20 | -0.0023 | [-0.0061, +0.0011] | 8/20 | 0.3242 | 1.0000 |
| HEx_avg | bar of each cell | rad-dino | 20 | -0.0115 | [-0.0160, -0.0074] | 4/20 | 0.0004 | 0.0326 |
| HEx_cka_select | bar of each cell | rad-dino | 20 | -0.0030 | [-0.0065, +0.0006] | 10/20 | 0.2117 | 1.0000 |
| HEx_cv_select | bar of each cell | rad-dino | 20 | -0.0023 | [-0.0058, +0.0012] | 8/20 | 0.3242 | 1.0000 |
| fid_hwe2_b1 | bar of each cell | rad-dino | 20 | -0.5675 | [-0.5806, -0.5562] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_b1_exp | bar of each cell | rad-dino | 20 | -0.5666 | [-0.5799, -0.5551] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | bar of each cell | rad-dino | 20 | +0.0025 | [-0.0022, +0.0071] | 14/20 | 0.3924 | 1.0000 |
| fid_hwe2_rule | bar of each cell | rad-dino | 20 | -0.1467 | [-0.1622, -0.1314] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_rule_exp | bar of each cell | rad-dino | 20 | -0.1799 | [-0.1914, -0.1676] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1 | bar of each cell | rad-dino | 20 | -0.5675 | [-0.5804, -0.5561] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | bar of each cell | rad-dino | 20 | -0.5671 | [-0.5801, -0.5556] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | bar of each cell | rad-dino | 20 | -0.0103 | [-0.0178, -0.0035] | 7/20 | 0.0263 | 1.0000 |
| fid_hwe3_rule | bar of each cell | rad-dino | 20 | -0.5119 | [-0.5314, -0.4926] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_rule_exp | bar of each cell | rad-dino | 20 | -0.5535 | [-0.5666, -0.5408] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5 | bar of each cell | rad-dino | 20 | -0.5684 | [-0.5817, -0.5572] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | bar of each cell | rad-dino | 20 | -0.5684 | [-0.5813, -0.5571] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | bar of each cell | rad-dino | 20 | -0.0116 | [-0.0217, -0.0018] | 9/20 | 0.0789 | 1.0000 |
| fid_zz2_rule | bar of each cell | rad-dino | 20 | -0.5684 | [-0.5812, -0.5569] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_rule_exp | bar of each cell | rad-dino | 20 | -0.5684 | [-0.5811, -0.5568] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | bar of each cell | rad-dino | 20 | -0.0840 | [-0.1032, -0.0655] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | bar of each cell | rad-dino | 20 | -0.0112 | [-0.0167, -0.0057] | 4/20 | 0.0041 | 0.2853 |
| pqk_hwe2_cvgrid | bar of each cell | rad-dino | 20 | -0.0091 | [-0.0145, -0.0041] | 7/20 | 0.0093 | 0.5673 |
| pqk_hwe2_rule_cv | bar of each cell | rad-dino | 20 | -0.0090 | [-0.0142, -0.0043] | 6/20 | 0.0053 | 0.3565 |
| pqk_hwe2_rule_med | bar of each cell | rad-dino | 20 | +0.0008 | [-0.0025, +0.0041] | 9/20 | 0.7105 | 1.0000 |
| pqk_hwe3_b1_cv | bar of each cell | rad-dino | 20 | -0.2076 | [-0.2259, -0.1889] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | bar of each cell | rad-dino | 20 | -0.0450 | [-0.0514, -0.0391] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | bar of each cell | rad-dino | 20 | -0.0080 | [-0.0124, -0.0036] | 5/20 | 0.0079 | 0.5056 |
| pqk_hwe3_rule_cv | bar of each cell | rad-dino | 20 | -0.0094 | [-0.0144, -0.0048] | 6/20 | 0.0019 | 0.1390 |
| pqk_hwe3_rule_med | bar of each cell | rad-dino | 20 | +0.0003 | [-0.0041, +0.0046] | 8/20 | 0.9231 | 1.0000 |
| pqk_zz2_b0.5_cv | bar of each cell | rad-dino | 20 | -0.1585 | [-0.1854, -0.1319] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | bar of each cell | rad-dino | 20 | -0.0885 | [-0.1000, -0.0771] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | bar of each cell | rad-dino | 20 | -0.0280 | [-0.0404, -0.0169] | 4/20 | 0.0006 | 0.0431 |
| pqk_zz2_rule_cv | bar of each cell | rad-dino | 20 | -0.1108 | [-0.1317, -0.0904] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | bar of each cell | rad-dino | 20 | -0.0636 | [-0.0731, -0.0544] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0800 | [-0.1051, -0.0564] | 1/20 | 0.0000 | 0.0023 |
| pqk_hwe2_b1_med | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0138 | [-0.0218, -0.0055] | 3/20 | 0.0152 | 0.8341 |
| pqk_hwe2_cvgrid | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0074 | [-0.0165, -0.0003] | 4/20 | 0.1240 | 1.0000 |
| pqk_hwe2_rule_cv | fid_hwe2_cv | medsiglip-448-v2 | 20 | -0.0077 | [-0.0171, -0.0003] | 8/20 | 0.1386 | 1.0000 |
| pqk_hwe2_rule_med | fid_hwe2_cv | medsiglip-448-v2 | 20 | +0.0046 | [+0.0003, +0.0091] | 12/20 | 0.1065 | 1.0000 |
| pqk_hwe3_b1_cv | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.1874 | [-0.2069, -0.1689] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0406 | [-0.0541, -0.0272] | 3/20 | 0.0003 | 0.0241 |
| pqk_hwe3_cvgrid | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0006 | [-0.0102, +0.0072] | 12/20 | 0.9530 | 1.0000 |
| pqk_hwe3_rule_cv | fid_hwe3_cv | medsiglip-448-v2 | 20 | -0.0031 | [-0.0144, +0.0074] | 10/20 | 0.6831 | 1.0000 |
| pqk_hwe3_rule_med | fid_hwe3_cv | medsiglip-448-v2 | 20 | +0.0105 | [+0.0032, +0.0184] | 12/20 | 0.0406 | 1.0000 |
| pqk_zz2_b0.5_cv | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.1986 | [-0.2347, -0.1624] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0968 | [-0.1121, -0.0810] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0185 | [-0.0253, -0.0115] | 5/20 | 0.0005 | 0.0389 |
| pqk_zz2_rule_cv | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0948 | [-0.1151, -0.0773] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_cv | medsiglip-448-v2 | 20 | -0.0561 | [-0.0655, -0.0464] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | fid_hwe2_cv | rad-dino | 20 | -0.0865 | [-0.1058, -0.0677] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | fid_hwe2_cv | rad-dino | 20 | -0.0137 | [-0.0190, -0.0076] | 3/20 | 0.0020 | 0.1410 |
| pqk_hwe2_cvgrid | fid_hwe2_cv | rad-dino | 20 | -0.0116 | [-0.0183, -0.0049] | 6/20 | 0.0113 | 0.6530 |
| pqk_hwe2_rule_cv | fid_hwe2_cv | rad-dino | 20 | -0.0115 | [-0.0184, -0.0052] | 6/20 | 0.0071 | 0.4607 |
| pqk_hwe2_rule_med | fid_hwe2_cv | rad-dino | 20 | -0.0017 | [-0.0062, +0.0025] | 8/20 | 0.5351 | 1.0000 |
| pqk_hwe3_b1_cv | fid_hwe3_cv | rad-dino | 20 | -0.1973 | [-0.2154, -0.1775] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_cv | rad-dino | 20 | -0.0347 | [-0.0444, -0.0245] | 2/20 | 0.0001 | 0.0052 |
| pqk_hwe3_cvgrid | fid_hwe3_cv | rad-dino | 20 | +0.0023 | [-0.0036, +0.0079] | 12/20 | 0.5470 | 1.0000 |
| pqk_hwe3_rule_cv | fid_hwe3_cv | rad-dino | 20 | +0.0008 | [-0.0053, +0.0073] | 9/20 | 0.8348 | 1.0000 |
| pqk_hwe3_rule_med | fid_hwe3_cv | rad-dino | 20 | +0.0105 | [+0.0019, +0.0198] | 9/20 | 0.0782 | 1.0000 |
| pqk_zz2_b0.5_cv | fid_zz2_cv | rad-dino | 20 | -0.1470 | [-0.1712, -0.1225] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_cv | rad-dino | 20 | -0.0770 | [-0.0864, -0.0673] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | fid_zz2_cv | rad-dino | 20 | -0.0164 | [-0.0258, -0.0072] | 6/20 | 0.0094 | 0.5673 |
| pqk_zz2_rule_cv | fid_zz2_cv | rad-dino | 20 | -0.0992 | [-0.1169, -0.0820] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_cv | rad-dino | 20 | -0.0520 | [-0.0608, -0.0435] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | fid_hwe2_b1_exp | medsiglip-448-v2 | 20 | +0.5430 | [+0.5277, +0.5579] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe2_rule_med | fid_hwe2_rule_exp | medsiglip-448-v2 | 20 | +0.1898 | [+0.1687, +0.2114] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_b1_exp | medsiglip-448-v2 | 20 | +0.5103 | [+0.4935, +0.5267] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_rule_med | fid_hwe3_rule_exp | medsiglip-448-v2 | 20 | +0.5266 | [+0.5114, +0.5417] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_b0.5_exp | medsiglip-448-v2 | 20 | +0.4570 | [+0.4428, +0.4713] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_rule_exp | medsiglip-448-v2 | 20 | +0.4977 | [+0.4850, +0.5097] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | fid_hwe2_b1_exp | rad-dino | 20 | +0.5555 | [+0.5452, +0.5663] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe2_rule_med | fid_hwe2_rule_exp | rad-dino | 20 | +0.1807 | [+0.1682, +0.1926] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | fid_hwe3_b1_exp | rad-dino | 20 | +0.5221 | [+0.5103, +0.5344] | 20/20 | 0.0000 | 0.0004 |
| pqk_hwe3_rule_med | fid_hwe3_rule_exp | rad-dino | 20 | +0.5537 | [+0.5428, +0.5651] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | fid_zz2_b0.5_exp | rad-dino | 20 | +0.4799 | [+0.4697, +0.4896] | 20/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | fid_zz2_rule_exp | rad-dino | 20 | +0.5048 | [+0.4955, +0.5142] | 20/20 | 0.0000 | 0.0004 |
| HE_avg | C9_avg | medsiglip-448-v2 | 20 | -0.0219 | [-0.0293, -0.0146] | 2/20 | 0.0001 | 0.0103 |
| HE_cka_select | C9_cka_select | medsiglip-448-v2 | 20 | +0.0141 | [+0.0090, +0.0194] | 14/20 | 0.0001 | 0.0105 |
| HE_cv_select | C9_cv_select | medsiglip-448-v2 | 20 | -0.0011 | [-0.0088, +0.0071] | 9/20 | 0.8465 | 1.0000 |
| HEx_avg | C9_avg | medsiglip-448-v2 | 20 | -0.0144 | [-0.0198, -0.0090] | 3/20 | 0.0004 | 0.0334 |
| HEx_cka_select | C9_cka_select | medsiglip-448-v2 | 20 | +0.0141 | [+0.0093, +0.0195] | 14/20 | 0.0001 | 0.0105 |
| HEx_cv_select | C9_cv_select | medsiglip-448-v2 | 20 | -0.0011 | [-0.0093, +0.0070] | 9/20 | 0.8465 | 1.0000 |
| HE_avg | C9_avg | rad-dino | 20 | -0.0162 | [-0.0205, -0.0121] | 2/20 | 0.0000 | 0.0011 |
| HE_cka_select | C9_cka_select | rad-dino | 20 | +0.0195 | [+0.0129, +0.0260] | 17/20 | 0.0002 | 0.0149 |
| HE_cv_select | C9_cv_select | rad-dino | 20 | +0.0042 | [-0.0013, +0.0119] | 9/20 | 0.4310 | 1.0000 |
| HEx_avg | C9_avg | rad-dino | 20 | -0.0101 | [-0.0141, -0.0062] | 5/20 | 0.0006 | 0.0499 |
| HEx_cka_select | C9_cka_select | rad-dino | 20 | +0.0240 | [+0.0175, +0.0310] | 18/20 | 0.0000 | 0.0013 |
| HEx_cv_select | C9_cv_select | rad-dino | 20 | +0.0042 | [-0.0014, +0.0122] | 9/20 | 0.4310 | 1.0000 |
| fid_hwe2_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5680, -0.5384] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | rbf_cv | medsiglip-448-v2 | 20 | +0.0033 | [-0.0025, +0.0095] | 12/20 | 0.4180 | 1.0000 |
| fid_hwe2_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.1819 | [-0.2017, -0.1608] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5680, -0.5386] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0026 | [-0.0095, +0.0036] | 10/20 | 0.5579 | 1.0000 |
| fid_hwe3_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5186 | [-0.5360, -0.5015] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5679, -0.5383] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | rbf_cv | medsiglip-448-v2 | 20 | +0.0003 | [-0.0108, +0.0124] | 11/20 | 0.9626 | 1.0000 |
| fid_zz2_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5684, -0.5380] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0767 | [-0.0982, -0.0551] | 1/20 | 0.0000 | 0.0018 |
| pqk_hwe2_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0105 | [-0.0194, -0.0015] | 7/20 | 0.0752 | 1.0000 |
| pqk_hwe2_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0041 | [-0.0119, +0.0029] | 9/20 | 0.4286 | 1.0000 |
| pqk_hwe2_rule_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0044 | [-0.0138, +0.0048] | 8/20 | 0.4484 | 1.0000 |
| pqk_hwe2_rule_med | rbf_cv | medsiglip-448-v2 | 20 | +0.0079 | [+0.0028, +0.0138] | 13/20 | 0.0214 | 1.0000 |
| pqk_hwe3_b1_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.1900 | [-0.2082, -0.1722] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0431 | [-0.0556, -0.0307] | 2/20 | 0.0001 | 0.0046 |
| pqk_hwe3_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0031 | [-0.0105, +0.0042] | 9/20 | 0.5390 | 1.0000 |
| pqk_hwe3_rule_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0057 | [-0.0155, +0.0039] | 7/20 | 0.3794 | 1.0000 |
| pqk_hwe3_rule_med | rbf_cv | medsiglip-448-v2 | 20 | +0.0080 | [+0.0020, +0.0146] | 13/20 | 0.0486 | 1.0000 |
| pqk_zz2_b0.5_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.1983 | [-0.2315, -0.1649] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0964 | [-0.1102, -0.0821] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0182 | [-0.0325, -0.0043] | 7/20 | 0.0528 | 1.0000 |
| pqk_zz2_rule_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0945 | [-0.1117, -0.0770] | 1/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0558 | [-0.0705, -0.0414] | 2/20 | 0.0000 | 0.0013 |
| fid_hwe2_b1_exp | rbf_cv | rad-dino | 20 | -0.5637 | [-0.5771, -0.5520] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe2_cv | rbf_cv | rad-dino | 20 | +0.0054 | [+0.0015, +0.0090] | 16/20 | 0.0310 | 1.0000 |
| fid_hwe2_rule_exp | rbf_cv | rad-dino | 20 | -0.1770 | [-0.1879, -0.1648] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_b1_exp | rbf_cv | rad-dino | 20 | -0.5642 | [-0.5768, -0.5526] | 0/20 | 0.0000 | 0.0004 |
| fid_hwe3_cv | rbf_cv | rad-dino | 20 | -0.0073 | [-0.0128, -0.0024] | 7/20 | 0.0340 | 1.0000 |
| fid_hwe3_rule_exp | rbf_cv | rad-dino | 20 | -0.5506 | [-0.5638, -0.5384] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_b0.5_exp | rbf_cv | rad-dino | 20 | -0.5655 | [-0.5784, -0.5535] | 0/20 | 0.0000 | 0.0004 |
| fid_zz2_cv | rbf_cv | rad-dino | 20 | -0.0087 | [-0.0195, +0.0010] | 9/20 | 0.2037 | 1.0000 |
| fid_zz2_rule_exp | rbf_cv | rad-dino | 20 | -0.5655 | [-0.5784, -0.5535] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_cv | rbf_cv | rad-dino | 20 | -0.0811 | [-0.0997, -0.0632] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe2_b1_med | rbf_cv | rad-dino | 20 | -0.0083 | [-0.0145, -0.0018] | 5/20 | 0.0527 | 1.0000 |
| pqk_hwe2_cvgrid | rbf_cv | rad-dino | 20 | -0.0062 | [-0.0110, -0.0017] | 7/20 | 0.0414 | 1.0000 |
| pqk_hwe2_rule_cv | rbf_cv | rad-dino | 20 | -0.0061 | [-0.0110, -0.0014] | 5/20 | 0.0550 | 1.0000 |
| pqk_hwe2_rule_med | rbf_cv | rad-dino | 20 | +0.0037 | [-0.0006, +0.0082] | 10/20 | 0.1985 | 1.0000 |
| pqk_hwe3_b1_cv | rbf_cv | rad-dino | 20 | -0.2047 | [-0.2220, -0.1869] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_b1_med | rbf_cv | rad-dino | 20 | -0.0421 | [-0.0484, -0.0355] | 0/20 | 0.0000 | 0.0004 |
| pqk_hwe3_cvgrid | rbf_cv | rad-dino | 20 | -0.0051 | [-0.0087, -0.0020] | 6/20 | 0.0143 | 0.8026 |
| pqk_hwe3_rule_cv | rbf_cv | rad-dino | 20 | -0.0065 | [-0.0120, -0.0015] | 6/20 | 0.0576 | 1.0000 |
| pqk_hwe3_rule_med | rbf_cv | rad-dino | 20 | +0.0032 | [-0.0021, +0.0088] | 10/20 | 0.3684 | 1.0000 |
| pqk_zz2_b0.5_cv | rbf_cv | rad-dino | 20 | -0.1556 | [-0.1821, -0.1304] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_b0.5_med | rbf_cv | rad-dino | 20 | -0.0856 | [-0.0962, -0.0752] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_cvgrid | rbf_cv | rad-dino | 20 | -0.0251 | [-0.0371, -0.0133] | 4/20 | 0.0019 | 0.1390 |
| pqk_zz2_rule_cv | rbf_cv | rad-dino | 20 | -0.1079 | [-0.1275, -0.0884] | 0/20 | 0.0000 | 0.0004 |
| pqk_zz2_rule_med | rbf_cv | rad-dino | 20 | -0.0607 | [-0.0708, -0.0510] | 0/20 | 0.0000 | 0.0004 |

## medsiglip-448-v2, q = 64 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| C9_avg | 0.754 | 0.570 |
| HE_avg | 0.752 | 0.556 |
| HEx_avg | 0.752 | 0.566 |
| C9_cv_select | 0.752 | 0.569 |
| fid_hwe3_cv | 0.751 | 0.567 |
| rbf_cv | 0.751 | 0.568 |
| pqk_hwe2_rule_med | 0.750 | 0.570 |
| pqk_hwe3_cvgrid | 0.750 | 0.570 |
| pqk_hwe2_cvgrid | 0.750 | 0.569 |
| linear | 0.749 | 0.572 |
| fid_hwe2_cv | 0.749 | 0.568 |
| HEx_cka_select | 0.749 | 0.564 |
| HE_cka_select | 0.749 | 0.564 |
| rbf_scale | 0.749 | 0.564 |
| HE_cv_select | 0.749 | 0.568 |
| HEx_cv_select | 0.749 | 0.568 |
| fid_zz2_cv | 0.748 | 0.573 |
| pqk_hwe2_rule_cv | 0.748 | 0.568 |
| pqk_hwe3_rule_med | 0.747 | 0.567 |
| pqk_hwe3_rule_cv | 0.747 | 0.567 |
| C9_cka_select | 0.746 | 0.534 |
| fid_hwe2_rule | 0.740 | 0.418 |
| pqk_zz2_cvgrid | 0.739 | 0.558 |
| pqk_hwe2_b1_cv | 0.735 | 0.497 |
| fid_hwe2_rule_exp | 0.734 | 0.400 |
| pqk_hwe2_b1_med | 0.733 | 0.554 |
| fid_hwe3_rule | 0.718 | 0.168 |
| fid_hwe3_rule_exp | 0.710 | 0.075 |
| pqk_hwe3_b1_cv | 0.709 | 0.427 |
| pqk_hwe3_b1_med | 0.701 | 0.522 |
| pqk_zz2_b0.5_cv | 0.653 | 0.442 |
| pqk_zz2_rule_cv | 0.653 | 0.442 |
| pqk_zz2_rule_med | 0.652 | 0.480 |
| pqk_zz2_b0.5_med | 0.652 | 0.480 |
| fid_hwe2_b1 | 0.651 | 0.000 |
| fid_hwe2_b1_exp | 0.651 | 0.000 |
| fid_hwe3_b1_exp | 0.605 | 0.000 |
| fid_hwe3_b1 | 0.605 | 0.000 |
| fid_zz2_b0.5_exp | 0.568 | 0.000 |
| fid_zz2_rule_exp | 0.568 | 0.000 |
| fid_zz2_rule | 0.568 | 0.000 |
| fid_zz2_b0.5 | 0.568 | 0.000 |

## medsiglip-448-v2, q = 128 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| C9_avg | 0.748 | 0.566 |
| C9_cv_select | 0.746 | 0.557 |
| HE_avg | 0.746 | 0.544 |
| fid_hwe2_cv | 0.746 | 0.555 |
| rbf_cv | 0.746 | 0.556 |
| pqk_hwe2_rule_med | 0.745 | 0.566 |
| HEx_avg | 0.745 | 0.550 |
| rbf_scale | 0.745 | 0.556 |
| HEx_cka_select | 0.745 | 0.556 |
| HE_cka_select | 0.745 | 0.556 |
| fid_hwe3_cv | 0.745 | 0.556 |
| HEx_cv_select | 0.745 | 0.559 |
| HE_cv_select | 0.745 | 0.559 |
| pqk_hwe2_rule_cv | 0.744 | 0.551 |
| pqk_hwe3_cvgrid | 0.744 | 0.552 |
| pqk_hwe2_cvgrid | 0.744 | 0.551 |
| pqk_hwe3_rule_med | 0.744 | 0.568 |
| C9_cka_select | 0.743 | 0.543 |
| pqk_hwe3_rule_cv | 0.743 | 0.551 |
| linear | 0.740 | 0.563 |
| fid_hwe2_rule | 0.740 | 0.405 |
| fid_zz2_cv | 0.738 | 0.541 |
| pqk_hwe2_b1_cv | 0.728 | 0.464 |
| pqk_zz2_cvgrid | 0.727 | 0.547 |
| pqk_hwe2_b1_med | 0.724 | 0.546 |
| fid_hwe2_rule_exp | 0.721 | 0.384 |
| fid_hwe3_rule | 0.710 | 0.137 |
| pqk_hwe3_b1_cv | 0.700 | 0.361 |
| pqk_hwe3_b1_med | 0.692 | 0.517 |
| fid_hwe3_rule_exp | 0.682 | 0.028 |
| pqk_zz2_rule_cv | 0.677 | 0.468 |
| pqk_zz2_rule_med | 0.674 | 0.508 |
| pqk_zz2_b0.5_cv | 0.639 | 0.355 |
| pqk_zz2_b0.5_med | 0.628 | 0.462 |
| fid_hwe2_b1 | 0.604 | 0.000 |
| fid_hwe2_b1_exp | 0.602 | 0.000 |
| fid_zz2_rule | 0.572 | 0.000 |
| fid_hwe3_b1 | 0.553 | 0.000 |
| fid_zz2_rule_exp | 0.552 | 0.000 |
| fid_hwe3_b1_exp | 0.541 | 0.000 |
| fid_zz2_b0.5 | 0.501 | 0.000 |
| fid_zz2_b0.5_exp | 0.500 | 0.000 |

## medsiglip-448-v2, q = 256 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| C9_avg | 0.736 | 0.549 |
| fid_hwe2_cv | 0.734 | 0.547 |
| HEx_avg | 0.734 | 0.526 |
| pqk_hwe2_rule_med | 0.734 | 0.549 |
| pqk_hwe3_rule_med | 0.734 | 0.549 |
| HE_avg | 0.733 | 0.519 |
| C9_cv_select | 0.733 | 0.544 |
| pqk_hwe3_cvgrid | 0.733 | 0.529 |
| pqk_hwe3_rule_cv | 0.733 | 0.526 |
| HEx_cv_select | 0.733 | 0.539 |
| HE_cv_select | 0.733 | 0.539 |
| pqk_hwe2_cvgrid | 0.733 | 0.527 |
| pqk_hwe2_rule_cv | 0.733 | 0.528 |
| C9_cka_select | 0.732 | 0.530 |
| HE_cka_select | 0.732 | 0.530 |
| HEx_cka_select | 0.732 | 0.530 |
| rbf_scale | 0.732 | 0.530 |
| rbf_cv | 0.730 | 0.536 |
| fid_hwe3_cv | 0.730 | 0.529 |
| linear | 0.726 | 0.552 |
| fid_zz2_cv | 0.725 | 0.547 |
| fid_hwe2_rule | 0.720 | 0.360 |
| pqk_hwe2_b1_med | 0.712 | 0.529 |
| pqk_zz2_cvgrid | 0.712 | 0.501 |
| pqk_hwe2_b1_cv | 0.711 | 0.470 |
| pqk_zz2_rule_cv | 0.688 | 0.467 |
| pqk_zz2_rule_med | 0.683 | 0.505 |
| pqk_hwe3_b1_cv | 0.679 | 0.302 |
| pqk_hwe3_b1_med | 0.677 | 0.493 |
| fid_hwe2_rule_exp | 0.673 | 0.332 |
| fid_hwe3_rule | 0.654 | 0.033 |
| fid_hwe3_rule_exp | 0.631 | 0.001 |
| pqk_zz2_b0.5_cv | 0.623 | 0.268 |
| pqk_zz2_b0.5_med | 0.612 | 0.429 |
| fid_zz2_rule | 0.547 | 0.000 |
| fid_zz2_rule_exp | 0.523 | 0.000 |
| fid_hwe2_b1 | 0.517 | 0.000 |
| fid_hwe2_b1_exp | 0.504 | 0.000 |
| fid_zz2_b0.5 | 0.500 | 0.000 |
| fid_zz2_b0.5_exp | 0.500 | 0.000 |
| fid_hwe3_b1_exp | 0.500 | 0.000 |
| fid_hwe3_b1 | 0.500 | 0.000 |

## rad-dino, q = 64 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| C9_avg | 0.757 | 0.576 |
| pqk_hwe3_cvgrid | 0.755 | 0.572 |
| pqk_hwe2_cvgrid | 0.755 | 0.573 |
| HE_avg | 0.755 | 0.568 |
| HEx_cka_select | 0.755 | 0.579 |
| rbf_scale | 0.755 | 0.579 |
| HE_cka_select | 0.755 | 0.571 |
| pqk_hwe2_rule_med | 0.755 | 0.578 |
| HEx_avg | 0.755 | 0.573 |
| rbf_cv | 0.755 | 0.575 |
| HEx_cv_select | 0.754 | 0.575 |
| HE_cv_select | 0.754 | 0.575 |
| fid_hwe3_cv | 0.754 | 0.576 |
| pqk_hwe2_rule_cv | 0.754 | 0.569 |
| pqk_hwe3_rule_med | 0.754 | 0.577 |
| C9_cka_select | 0.753 | 0.573 |
| fid_hwe2_cv | 0.752 | 0.577 |
| C9_cv_select | 0.752 | 0.569 |
| pqk_hwe3_rule_cv | 0.752 | 0.567 |
| linear | 0.749 | 0.574 |
| fid_hwe2_rule | 0.749 | 0.501 |
| pqk_hwe2_b1_cv | 0.747 | 0.540 |
| fid_hwe2_rule_exp | 0.747 | 0.479 |
| pqk_hwe2_b1_med | 0.745 | 0.568 |
| fid_zz2_cv | 0.744 | 0.568 |
| pqk_zz2_cvgrid | 0.734 | 0.558 |
| fid_hwe3_rule | 0.730 | 0.112 |
| fid_hwe3_rule_exp | 0.728 | 0.035 |
| pqk_hwe3_b1_cv | 0.723 | 0.465 |
| pqk_hwe3_b1_med | 0.717 | 0.541 |
| pqk_zz2_b0.5_med | 0.674 | 0.495 |
| pqk_zz2_rule_med | 0.674 | 0.495 |
| pqk_zz2_rule_cv | 0.672 | 0.478 |
| pqk_zz2_b0.5_cv | 0.672 | 0.478 |
| fid_hwe2_b1_exp | 0.656 | 0.003 |
| fid_hwe2_b1 | 0.655 | 0.003 |
| fid_hwe3_b1 | 0.614 | 0.003 |
| fid_hwe3_b1_exp | 0.613 | 0.003 |
| fid_zz2_b0.5 | 0.583 | 0.000 |
| fid_zz2_rule | 0.583 | 0.000 |
| fid_zz2_rule_exp | 0.583 | 0.000 |
| fid_zz2_b0.5_exp | 0.583 | 0.000 |

## rad-dino, q = 128 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| C9_avg | 0.749 | 0.568 |
| HE_cv_select | 0.749 | 0.567 |
| HEx_cv_select | 0.749 | 0.567 |
| HEx_avg | 0.749 | 0.559 |
| HEx_cka_select | 0.749 | 0.567 |
| rbf_scale | 0.749 | 0.567 |
| HE_avg | 0.749 | 0.555 |
| pqk_hwe3_cvgrid | 0.749 | 0.562 |
| HE_cka_select | 0.749 | 0.561 |
| rbf_cv | 0.749 | 0.563 |
| fid_hwe3_cv | 0.749 | 0.556 |
| pqk_hwe2_rule_med | 0.749 | 0.567 |
| pqk_hwe2_rule_cv | 0.748 | 0.562 |
| pqk_hwe2_cvgrid | 0.748 | 0.555 |
| fid_hwe2_cv | 0.748 | 0.575 |
| pqk_hwe3_rule_cv | 0.748 | 0.562 |
| C9_cv_select | 0.748 | 0.559 |
| pqk_hwe3_rule_med | 0.748 | 0.567 |
| C9_cka_select | 0.748 | 0.548 |
| fid_hwe2_rule | 0.744 | 0.451 |
| linear | 0.742 | 0.561 |
| fid_zz2_cv | 0.739 | 0.560 |
| pqk_hwe2_b1_cv | 0.738 | 0.478 |
| fid_hwe2_rule_exp | 0.735 | 0.409 |
| pqk_hwe2_b1_med | 0.733 | 0.558 |
| pqk_zz2_cvgrid | 0.729 | 0.554 |
| fid_hwe3_rule | 0.726 | 0.048 |
| fid_hwe3_rule_exp | 0.717 | 0.005 |
| pqk_hwe3_b1_cv | 0.709 | 0.366 |
| pqk_hwe3_b1_med | 0.700 | 0.524 |
| pqk_zz2_rule_cv | 0.683 | 0.475 |
| pqk_zz2_rule_med | 0.682 | 0.510 |
| pqk_zz2_b0.5_med | 0.652 | 0.478 |
| pqk_zz2_b0.5_cv | 0.650 | 0.417 |
| fid_hwe2_b1_exp | 0.602 | 0.003 |
| fid_hwe2_b1 | 0.602 | 0.000 |
| fid_zz2_rule | 0.590 | 0.000 |
| fid_hwe3_b1 | 0.574 | 0.000 |
| fid_zz2_rule_exp | 0.565 | 0.000 |
| fid_hwe3_b1_exp | 0.551 | 0.001 |
| fid_zz2_b0.5 | 0.502 | 0.000 |
| fid_zz2_b0.5_exp | 0.500 | 0.000 |

## rad-dino, q = 256 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| C9_avg | 0.745 | 0.556 |
| pqk_hwe3_rule_med | 0.745 | 0.562 |
| pqk_hwe2_rule_med | 0.744 | 0.563 |
| rbf_scale | 0.744 | 0.551 |
| HEx_cka_select | 0.744 | 0.551 |
| HE_cka_select | 0.744 | 0.551 |
| HEx_avg | 0.743 | 0.539 |
| rbf_cv | 0.743 | 0.558 |
| fid_hwe2_cv | 0.743 | 0.561 |
| HE_avg | 0.743 | 0.530 |
| C9_cv_select | 0.743 | 0.558 |
| fid_hwe3_cv | 0.742 | 0.543 |
| HE_cv_select | 0.742 | 0.556 |
| HEx_cv_select | 0.742 | 0.556 |
| pqk_hwe2_rule_cv | 0.742 | 0.547 |
| pqk_hwe2_cvgrid | 0.742 | 0.550 |
| pqk_hwe3_rule_cv | 0.742 | 0.549 |
| pqk_hwe3_cvgrid | 0.741 | 0.547 |
| C9_cka_select | 0.741 | 0.502 |
| linear | 0.737 | 0.556 |
| fid_hwe2_rule | 0.732 | 0.314 |
| pqk_hwe2_b1_med | 0.725 | 0.546 |
| fid_zz2_cv | 0.725 | 0.542 |
| pqk_hwe2_b1_cv | 0.725 | 0.435 |
| pqk_zz2_cvgrid | 0.711 | 0.509 |
| pqk_hwe3_b1_cv | 0.692 | 0.252 |
| fid_hwe2_rule_exp | 0.692 | 0.277 |
| pqk_zz2_rule_cv | 0.687 | 0.420 |
| pqk_hwe3_b1_med | 0.684 | 0.505 |
| pqk_zz2_rule_med | 0.684 | 0.509 |
| fid_hwe3_rule | 0.681 | 0.009 |
| fid_hwe3_rule_exp | 0.659 | 0.004 |
| pqk_zz2_b0.5_cv | 0.635 | 0.335 |
| pqk_zz2_b0.5_med | 0.633 | 0.467 |
| fid_zz2_rule | 0.551 | 0.000 |
| fid_hwe2_b1 | 0.525 | 0.000 |
| fid_zz2_rule_exp | 0.516 | 0.000 |
| fid_hwe2_b1_exp | 0.507 | 0.000 |
| fid_zz2_b0.5 | 0.500 | 0.000 |
| fid_zz2_b0.5_exp | 0.500 | 0.000 |
| fid_hwe3_b1_exp | 0.500 | 0.000 |
| fid_hwe3_b1 | 0.500 | 0.000 |
