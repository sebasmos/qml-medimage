# A third feature-map family at q = 64, 128, 256 (issue #60, follow-up F1)

Hamiltonian evolution of a transverse-field Ising chain with data-dependent couplings (`tfi`: per repetition Rx(2 a_i) on every qubit, then exp(-i a_i a_{i+1} Z_i Z_{i+1}) on every neighbouring pair; a final Rx layer), 2 repetitions (`tfi2`, bond dimension 4) and 3 (`tfi3`, bond dimension 8), exact by a batched matrix-product-state simulation on GPUs (checked against qiskit in `test_mps_fam.py`). Balanced SVC, C = 1; the Gram is not rounded; tuned choices by 5-fold cross-validated AUC on the training rows: `fid_<c>_cv` the angle scale, `pqk_<c>_cvgrid` the angle scale and the gamma multiplier, `rbf_cv` the RBF width. Angle-scale grid 1, 1/2, ..., 1/1024 and the bandwidth rule (C4 stopped at 1/128). `_b1` is the original scale, `_rule` the bandwidth rule 1 / sqrt(q / 16), `_exp` the exponential footing, `_med` the median-gamma projected kernel. Contrasts: mean paired difference over seeds, 90 percent bootstrap interval, wins, exact paired sign-flip p; `p_holm` is Holm over ALL pooled contrasts of that metric in `fam_comparison.csv`.

## Concentration and geometry of the training Gram (mean over seeds; raw = unrounded fidelity)

| model | q | kernel | off_mean | off_std | frac_below_1e-3 | log10_median_raw | frac_raw_below_1e-16 | frac_raw_below_1e-30 | eff_rank | cka | g_rbf_to_k | g_k_to_rbf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448-v2 | 64 | fid_tfi2_b1 | 0.0 | 0.0 | 1.0 | -24.9127 | 0.9963 | 0.0767 | 1896.15 | 0.023 | 0.2293 | 4.2202 |
| medsiglip-448-v2 | 64 | fid_tfi2_rule | 0.0 | 0.0001 | 0.9999 | -11.8082 | 0.0934 | 0.0 | 1896.1441 | 0.023 | 0.2322 | 4.22 |
| medsiglip-448-v2 | 64 | fid_tfi3_b1 | 0.0 | 0.0 | 1.0 | -27.2027 | 0.9998 | 0.2117 | 1896.15 | 0.023 | 0.2293 | 4.2202 |
| medsiglip-448-v2 | 64 | fid_tfi3_rule | 0.0 | 0.0 | 1.0 | -19.2667 | 0.8074 | 0.005 | 1896.1499 | 0.023 | 0.2293 | 4.2202 |
| medsiglip-448-v2 | 64 | fidexp_tfi2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7279 | 1.4502 |
| medsiglip-448-v2 | 64 | fidexp_tfi2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2673 | 0.023 | 1.7279 | 1.4501 |
| medsiglip-448-v2 | 64 | fidexp_tfi3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7279 | 1.4502 |
| medsiglip-448-v2 | 64 | fidexp_tfi3_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7279 | 1.4502 |
| medsiglip-448-v2 | 64 | pqk_tfi2_b1 | 0.3698 | 0.0361 | 0.0 | nan | nan | nan | 115.1423 | 0.0209 | 1.7105 | 1.2757 |
| medsiglip-448-v2 | 64 | pqk_tfi2_rule | 0.372 | 0.0619 | 0.0 | nan | nan | nan | 100.7072 | 0.0376 | 1.5415 | 1.0028 |
| medsiglip-448-v2 | 64 | pqk_tfi3_b1 | 0.3693 | 0.0332 | 0.0 | nan | nan | nan | 117.7158 | 0.0151 | 1.7519 | 1.3714 |
| medsiglip-448-v2 | 64 | pqk_tfi3_rule | 0.3714 | 0.0512 | 0.0 | nan | nan | nan | 107.1659 | 0.0311 | 1.5957 | 1.1128 |
| medsiglip-448-v2 | 64 | rbf_g1 | 0.1781 | 0.0714 | 0.0 | nan | nan | nan | 364.9938 | 0.0491 | nan | nan |
| medsiglip-448-v2 | 128 | fid_tfi2_b1 | 0.0 | 0.0 | 1.0 | -48.918 | 1.0 | 0.9997 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fid_tfi2_rule | 0.0 | 0.0 | 1.0 | -10.0541 | 0.0315 | 0.0002 | 1896.1495 | 0.023 | 0.2291 | 4.2803 |
| medsiglip-448-v2 | 128 | fid_tfi3_b1 | 0.0 | 0.0 | 1.0 | -54.3618 | 1.0 | 1.0 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fid_tfi3_rule | 0.0 | 0.0 | 1.0 | -19.194 | 0.7651 | 0.0308 | 1896.15 | 0.023 | 0.2289 | 4.2804 |
| medsiglip-448-v2 | 128 | fidexp_tfi2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | fidexp_tfi2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2676 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | fidexp_tfi3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | fidexp_tfi3_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.7812 | 1.325 |
| medsiglip-448-v2 | 128 | pqk_tfi2_b1 | 0.3693 | 0.0273 | 0.0 | nan | nan | nan | 142.1745 | 0.0213 | 1.7494 | 1.146 |
| medsiglip-448-v2 | 128 | pqk_tfi2_rule | 0.3692 | 0.0686 | 0.0 | nan | nan | nan | 121.8483 | 0.0368 | 1.4921 | 0.8697 |
| medsiglip-448-v2 | 128 | pqk_tfi3_b1 | 0.3686 | 0.0236 | 0.0 | nan | nan | nan | 144.9523 | 0.0169 | 1.8026 | 1.2517 |
| medsiglip-448-v2 | 128 | pqk_tfi3_rule | 0.3696 | 0.0609 | 0.0 | nan | nan | nan | 127.5642 | 0.0341 | 1.5269 | 0.9068 |
| medsiglip-448-v2 | 128 | rbf_g1 | 0.1829 | 0.0672 | 0.0 | nan | nan | nan | 451.5223 | 0.0426 | nan | nan |
| medsiglip-448-v2 | 256 | fid_tfi2_b1 | 0.0 | 0.0 | 1.0 | -97.9504 | 1.0 | 1.0 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fid_tfi2_rule | 0.0 | 0.0 | 1.0 | -9.1468 | 0.0075 | 0.0 | 1896.15 | 0.023 | 0.2284 | 4.2282 |
| medsiglip-448-v2 | 256 | fid_tfi3_b1 | 0.0 | 0.0 | 1.0 | -109.2158 | 1.0 | 1.0 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fid_tfi3_rule | 0.0 | 0.0 | 1.0 | -17.0147 | 0.6033 | 0.0103 | 1896.15 | 0.023 | 0.2285 | 4.2282 |
| medsiglip-448-v2 | 256 | fidexp_tfi2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | fidexp_tfi2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2677 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | fidexp_tfi3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | fidexp_tfi3_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2678 | 0.023 | 1.8331 | 1.2484 |
| medsiglip-448-v2 | 256 | pqk_tfi2_b1 | 0.369 | 0.0206 | 0.0 | nan | nan | nan | 168.2542 | 0.0223 | 1.7971 | 1.0873 |
| medsiglip-448-v2 | 256 | pqk_tfi2_rule | 0.3674 | 0.0701 | 0.0 | nan | nan | nan | 146.2622 | 0.0337 | 1.4906 | 0.8268 |
| medsiglip-448-v2 | 256 | pqk_tfi3_b1 | 0.3683 | 0.0167 | 0.0 | nan | nan | nan | 170.8614 | 0.019 | 1.8545 | 1.1896 |
| medsiglip-448-v2 | 256 | pqk_tfi3_rule | 0.3678 | 0.0659 | 0.0 | nan | nan | nan | 150.2712 | 0.033 | 1.5086 | 0.8396 |
| medsiglip-448-v2 | 256 | rbf_g1 | 0.1782 | 0.0623 | 0.0 | nan | nan | nan | 560.923 | 0.0371 | nan | nan |
| rad-dino | 64 | fid_tfi2_b1 | 0.0 | 0.0 | 1.0 | -24.0951 | 0.9947 | 0.0461 | 1896.0933 | 0.023 | 0.2311 | 4.7963 |
| rad-dino | 64 | fid_tfi2_rule | 0.0 | 0.0005 | 0.9999 | -10.9373 | 0.0431 | 0.0 | 1895.5729 | 0.023 | 0.2792 | 4.7962 |
| rad-dino | 64 | fid_tfi3_b1 | 0.0 | 0.0 | 1.0 | -26.4938 | 0.9997 | 0.1553 | 1896.0999 | 0.023 | 0.2295 | 4.7963 |
| rad-dino | 64 | fid_tfi3_rule | 0.0 | 0.0002 | 1.0 | -18.2306 | 0.7419 | 0.0015 | 1895.9531 | 0.023 | 0.2504 | 4.7963 |
| rad-dino | 64 | fidexp_tfi2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2638 | 0.023 | 1.5203 | 1.2168 |
| rad-dino | 64 | fidexp_tfi2_rule | 0.3679 | 0.0002 | 0.0 | nan | nan | nan | 227.2417 | 0.023 | 1.5203 | 1.2166 |
| rad-dino | 64 | fidexp_tfi3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.5203 | 1.2168 |
| rad-dino | 64 | fidexp_tfi3_rule | 0.3679 | 0.0001 | 0.0 | nan | nan | nan | 227.2588 | 0.023 | 1.5203 | 1.2167 |
| rad-dino | 64 | pqk_tfi2_b1 | 0.3697 | 0.0362 | 0.0 | nan | nan | nan | 114.8736 | 0.0169 | 1.5113 | 1.1222 |
| rad-dino | 64 | pqk_tfi2_rule | 0.3707 | 0.0579 | 0.0 | nan | nan | nan | 101.6713 | 0.0307 | 1.3352 | 0.9075 |
| rad-dino | 64 | pqk_tfi3_b1 | 0.3693 | 0.0338 | 0.0 | nan | nan | nan | 117.503 | 0.0131 | 1.5476 | 1.1955 |
| rad-dino | 64 | pqk_tfi3_rule | 0.3707 | 0.0481 | 0.0 | nan | nan | nan | 107.6731 | 0.0261 | 1.397 | 0.974 |
| rad-dino | 64 | rbf_g1 | 0.2353 | 0.0732 | 0.0 | nan | nan | nan | 233.4248 | 0.0356 | nan | nan |
| rad-dino | 128 | fid_tfi2_b1 | 0.0 | 0.0 | 1.0 | -48.2364 | 1.0 | 0.9999 | 1896.1 | 0.023 | 0.2291 | 4.6284 |
| rad-dino | 128 | fid_tfi2_rule | 0.0 | 0.0003 | 1.0 | -9.8143 | 0.0177 | 0.0008 | 1895.8603 | 0.023 | 0.2596 | 4.6283 |
| rad-dino | 128 | fid_tfi3_b1 | 0.0 | 0.0 | 1.0 | -53.4836 | 1.0 | 1.0 | 1896.1 | 0.023 | 0.2291 | 4.6284 |
| rad-dino | 128 | fid_tfi3_rule | 0.0 | 0.0001 | 1.0 | -18.8525 | 0.7838 | 0.0155 | 1896.0577 | 0.023 | 0.2369 | 4.6284 |
| rad-dino | 128 | fidexp_tfi2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.5584 | 1.1459 |
| rad-dino | 128 | fidexp_tfi2_rule | 0.3679 | 0.0001 | 0.0 | nan | nan | nan | 227.2549 | 0.023 | 1.5585 | 1.1458 |
| rad-dino | 128 | fidexp_tfi3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.5584 | 1.1459 |
| rad-dino | 128 | fidexp_tfi3_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2626 | 0.023 | 1.5584 | 1.1458 |
| rad-dino | 128 | pqk_tfi2_b1 | 0.369 | 0.0261 | 0.0 | nan | nan | nan | 142.5923 | 0.0182 | 1.5404 | 1.0546 |
| rad-dino | 128 | pqk_tfi2_rule | 0.3677 | 0.0585 | 0.0 | nan | nan | nan | 124.5141 | 0.0297 | 1.3282 | 0.8412 |
| rad-dino | 128 | pqk_tfi3_b1 | 0.3686 | 0.0237 | 0.0 | nan | nan | nan | 144.9775 | 0.0154 | 1.5795 | 1.1244 |
| rad-dino | 128 | pqk_tfi3_rule | 0.3683 | 0.0517 | 0.0 | nan | nan | nan | 129.9913 | 0.0285 | 1.3581 | 0.8652 |
| rad-dino | 128 | rbf_g1 | 0.2189 | 0.0614 | 0.0 | nan | nan | nan | 345.8686 | 0.0324 | nan | nan |
| rad-dino | 256 | fid_tfi2_b1 | 0.0 | 0.0 | 1.0 | -97.9467 | 1.0 | 1.0 | 1896.1 | 0.023 | 0.2288 | 4.3648 |
| rad-dino | 256 | fid_tfi2_rule | 0.0 | 0.0001 | 1.0 | -9.346 | 0.0056 | 0.0 | 1896.0524 | 0.023 | 0.2395 | 4.3647 |
| rad-dino | 256 | fid_tfi3_b1 | 0.0 | 0.0 | 1.0 | -108.4192 | 1.0 | 1.0 | 1896.1 | 0.023 | 0.2288 | 4.3648 |
| rad-dino | 256 | fid_tfi3_rule | 0.0 | 0.0 | 1.0 | -17.3867 | 0.6705 | 0.0074 | 1896.0966 | 0.023 | 0.23 | 4.3647 |
| rad-dino | 256 | fidexp_tfi2_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | fidexp_tfi2_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2624 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | fidexp_tfi3_b1 | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.264 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | fidexp_tfi3_rule | 0.3679 | 0.0 | 0.0 | nan | nan | nan | 227.2639 | 0.023 | 1.6697 | 1.1062 |
| rad-dino | 256 | pqk_tfi2_b1 | 0.3687 | 0.0192 | 0.0 | nan | nan | nan | 168.9278 | 0.0196 | 1.6471 | 1.0132 |
| rad-dino | 256 | pqk_tfi2_rule | 0.3666 | 0.0592 | 0.0 | nan | nan | nan | 148.9678 | 0.0273 | 1.4013 | 0.8011 |
| rad-dino | 256 | pqk_tfi3_b1 | 0.3683 | 0.0167 | 0.0 | nan | nan | nan | 170.949 | 0.0176 | 1.6901 | 1.0836 |
| rad-dino | 256 | pqk_tfi3_rule | 0.367 | 0.0555 | 0.0 | nan | nan | nan | 152.9583 | 0.0271 | 1.4159 | 0.811 |
| rad-dino | 256 | rbf_g1 | 0.1936 | 0.0546 | 0.0 | nan | nan | nan | 509.0782 | 0.0295 | nan | nan |

## Where the CV picks sit in their grids (a pick at the end means the tuned kernel is a lower bound on what tuning can reach)

| method | model | q | runs | smallest_scale | largest_scale | median_scale | smallest_mult | largest_mult |
|---|---|---|---|---|---|---|---|---|
| fid_tfi2_cv | medsiglip-448-v2 | 64 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi2_cv | medsiglip-448-v2 | 128 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi2_cv | medsiglip-448-v2 | 256 | 20 | 0.0 | 0.0 | 0.031 | 0.0 | 0.0 |
| fid_tfi2_cv | rad-dino | 64 | 20 | 0.0 | 0.0 | 0.125 | 0.0 | 0.0 |
| fid_tfi2_cv | rad-dino | 128 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi2_cv | rad-dino | 256 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi3_cv | medsiglip-448-v2 | 64 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi3_cv | medsiglip-448-v2 | 128 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi3_cv | medsiglip-448-v2 | 256 | 20 | 0.0 | 0.0 | 0.031 | 0.0 | 0.0 |
| fid_tfi3_cv | rad-dino | 64 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi3_cv | rad-dino | 128 | 20 | 0.0 | 0.0 | 0.062 | 0.0 | 0.0 |
| fid_tfi3_cv | rad-dino | 256 | 20 | 0.0 | 0.0 | 0.031 | 0.0 | 0.0 |
| pqk_tfi2_cvgrid | medsiglip-448-v2 | 64 | 20 | 0.05 | 0.0 | 0.023 | 0.2 | 0.0 |
| pqk_tfi2_cvgrid | medsiglip-448-v2 | 128 | 20 | 0.1 | 0.0 | 0.047 | 0.35 | 0.0 |
| pqk_tfi2_cvgrid | medsiglip-448-v2 | 256 | 20 | 0.2 | 0.0 | 0.016 | 0.4 | 0.0 |
| pqk_tfi2_cvgrid | rad-dino | 64 | 20 | 0.05 | 0.0 | 0.031 | 0.05 | 0.0 |
| pqk_tfi2_cvgrid | rad-dino | 128 | 20 | 0.05 | 0.0 | 0.125 | 0.05 | 0.0 |
| pqk_tfi2_cvgrid | rad-dino | 256 | 20 | 0.05 | 0.0 | 0.125 | 0.25 | 0.0 |
| pqk_tfi3_cvgrid | medsiglip-448-v2 | 64 | 20 | 0.05 | 0.0 | 0.018 | 0.25 | 0.0 |
| pqk_tfi3_cvgrid | medsiglip-448-v2 | 128 | 20 | 0.1 | 0.0 | 0.047 | 0.4 | 0.0 |
| pqk_tfi3_cvgrid | medsiglip-448-v2 | 256 | 20 | 0.1 | 0.0 | 0.008 | 0.4 | 0.0 |
| pqk_tfi3_cvgrid | rad-dino | 64 | 20 | 0.25 | 0.0 | 0.039 | 0.1 | 0.0 |
| pqk_tfi3_cvgrid | rad-dino | 128 | 20 | 0.1 | 0.0 | 0.125 | 0.05 | 0.0 |
| pqk_tfi3_cvgrid | rad-dino | 256 | 20 | 0.0 | 0.0 | 0.094 | 0.25 | 0.0 |

## Contrasts on AUC, pooled over q = 64, 128, 256 (per-seed mean of the three cells)

| method | minus | encoder | seeds | mean delta | 90% CI | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| fid_tfi2_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.2182 | [-0.2297, -0.2061] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.2224 | [-0.2340, -0.2101] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | bar of each cell | medsiglip-448-v2 | 20 | +0.0004 | [-0.0007, +0.0014] | 12/20 | 0.5756 | 1.0000 |
| fid_tfi2_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.0867 | [-0.0957, -0.0782] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.0865 | [-0.0956, -0.0777] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.2344 | [-0.2487, -0.2199] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.2408 | [-0.2532, -0.2276] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0006 | [-0.0019, +0.0005] | 11/20 | 0.4080 | 1.0000 |
| fid_tfi3_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.1239 | [-0.1361, -0.1119] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.1241 | [-0.1365, -0.1124] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.1045 | [-0.1175, -0.0904] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0004 | [-0.0016, +0.0008] | 9/20 | 0.6215 | 1.0000 |
| pqk_tfi2_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0070 | [-0.0105, -0.0034] | 4/20 | 0.0061 | 0.1472 |
| pqk_tfi3_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.1484 | [-0.1623, -0.1346] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0005 | [-0.0016, +0.0007] | 11/20 | 0.5376 | 1.0000 |
| pqk_tfi3_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0194 | [-0.0243, -0.0146] | 2/20 | 0.0000 | 0.0002 |
| fid_tfi2_b1 | bar of each cell | rad-dino | 20 | -0.2253 | [-0.2336, -0.2174] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | bar of each cell | rad-dino | 20 | -0.2274 | [-0.2357, -0.2194] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | bar of each cell | rad-dino | 20 | -0.0013 | [-0.0028, +0.0001] | 6/20 | 0.1576 | 1.0000 |
| fid_tfi2_rule | bar of each cell | rad-dino | 20 | -0.0887 | [-0.0988, -0.0787] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | bar of each cell | rad-dino | 20 | -0.0887 | [-0.0989, -0.0786] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | bar of each cell | rad-dino | 20 | -0.2415 | [-0.2555, -0.2287] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | bar of each cell | rad-dino | 20 | -0.2477 | [-0.2602, -0.2369] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | bar of each cell | rad-dino | 20 | -0.0011 | [-0.0027, +0.0005] | 10/20 | 0.2871 | 1.0000 |
| fid_tfi3_rule | bar of each cell | rad-dino | 20 | -0.1337 | [-0.1441, -0.1238] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | bar of each cell | rad-dino | 20 | -0.1339 | [-0.1440, -0.1238] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | bar of each cell | rad-dino | 20 | -0.1164 | [-0.1278, -0.1042] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | bar of each cell | rad-dino | 20 | -0.0014 | [-0.0027, +0.0000] | 7/20 | 0.1267 | 1.0000 |
| pqk_tfi2_rule_med | bar of each cell | rad-dino | 20 | -0.0040 | [-0.0065, -0.0015] | 6/20 | 0.0171 | 0.3935 |
| pqk_tfi3_b1_med | bar of each cell | rad-dino | 20 | -0.1769 | [-0.1914, -0.1632] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | bar of each cell | rad-dino | 20 | -0.0013 | [-0.0026, +0.0000] | 8/20 | 0.1250 | 1.0000 |
| pqk_tfi3_rule_med | bar of each cell | rad-dino | 20 | -0.0135 | [-0.0170, -0.0099] | 2/20 | 0.0000 | 0.0013 |
| pqk_tfi2_cvgrid | fid_tfi2_cv | medsiglip-448-v2 | 20 | -0.0008 | [-0.0016, +0.0001] | 7/20 | 0.1700 | 1.0000 |
| pqk_tfi3_cvgrid | fid_tfi3_cv | medsiglip-448-v2 | 20 | +0.0002 | [-0.0010, +0.0014] | 9/20 | 0.8079 | 1.0000 |
| pqk_tfi2_cvgrid | fid_tfi2_cv | rad-dino | 20 | -0.0000 | [-0.0011, +0.0012] | 7/20 | 0.9493 | 1.0000 |
| pqk_tfi3_cvgrid | fid_tfi3_cv | rad-dino | 20 | -0.0002 | [-0.0012, +0.0008] | 9/20 | 0.7410 | 1.0000 |
| pqk_tfi2_b1_med | fid_tfi2_b1_exp | medsiglip-448-v2 | 20 | +0.1180 | [+0.1012, +0.1352] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi2_rule_med | fid_tfi2_rule_exp | medsiglip-448-v2 | 20 | +0.0795 | [+0.0712, +0.0883] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_b1_med | fid_tfi3_b1_exp | medsiglip-448-v2 | 20 | +0.0924 | [+0.0749, +0.1095] | 19/20 | 0.0000 | 0.0002 |
| pqk_tfi3_rule_med | fid_tfi3_rule_exp | medsiglip-448-v2 | 20 | +0.1047 | [+0.0930, +0.1157] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | fid_tfi2_b1_exp | rad-dino | 20 | +0.1111 | [+0.0992, +0.1237] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi2_rule_med | fid_tfi2_rule_exp | rad-dino | 20 | +0.0847 | [+0.0752, +0.0942] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_b1_med | fid_tfi3_b1_exp | rad-dino | 20 | +0.0708 | [+0.0580, +0.0841] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_rule_med | fid_tfi3_rule_exp | rad-dino | 20 | +0.1204 | [+0.1098, +0.1313] | 20/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1 | rbf_cv | medsiglip-448-v2 | 20 | -0.2176 | [-0.2296, -0.2057] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.2219 | [-0.2338, -0.2094] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | rbf_cv | medsiglip-448-v2 | 20 | +0.0009 | [-0.0000, +0.0019] | 12/20 | 0.1402 | 1.0000 |
| fid_tfi2_rule | rbf_cv | medsiglip-448-v2 | 20 | -0.0862 | [-0.0951, -0.0776] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.0859 | [-0.0949, -0.0772] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | rbf_cv | medsiglip-448-v2 | 20 | -0.2338 | [-0.2482, -0.2186] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.2402 | [-0.2534, -0.2269] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0001 | [-0.0014, +0.0012] | 11/20 | 0.9256 | 1.0000 |
| fid_tfi3_rule | rbf_cv | medsiglip-448-v2 | 20 | -0.1234 | [-0.1357, -0.1116] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.1236 | [-0.1356, -0.1122] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.1039 | [-0.1174, -0.0902] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | +0.0002 | [-0.0011, +0.0014] | 10/20 | 0.8175 | 1.0000 |
| pqk_tfi2_rule_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0064 | [-0.0103, -0.0025] | 5/20 | 0.0180 | 0.3953 |
| pqk_tfi3_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.1479 | [-0.1623, -0.1346] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | +0.0001 | [-0.0011, +0.0014] | 10/20 | 0.8845 | 1.0000 |
| pqk_tfi3_rule_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0188 | [-0.0241, -0.0138] | 2/20 | 0.0000 | 0.0006 |
| fid_tfi2_b1 | rbf_cv | rad-dino | 20 | -0.2247 | [-0.2331, -0.2169] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | rbf_cv | rad-dino | 20 | -0.2268 | [-0.2350, -0.2188] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | rbf_cv | rad-dino | 20 | -0.0007 | [-0.0018, +0.0004] | 10/20 | 0.3092 | 1.0000 |
| fid_tfi2_rule | rbf_cv | rad-dino | 20 | -0.0881 | [-0.0981, -0.0787] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | rbf_cv | rad-dino | 20 | -0.0881 | [-0.0977, -0.0786] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | rbf_cv | rad-dino | 20 | -0.2409 | [-0.2542, -0.2281] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | rbf_cv | rad-dino | 20 | -0.2471 | [-0.2591, -0.2358] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | rbf_cv | rad-dino | 20 | -0.0005 | [-0.0013, +0.0004] | 9/20 | 0.3749 | 1.0000 |
| fid_tfi3_rule | rbf_cv | rad-dino | 20 | -0.1331 | [-0.1431, -0.1233] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | rbf_cv | rad-dino | 20 | -0.1332 | [-0.1435, -0.1238] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | rbf_cv | rad-dino | 20 | -0.1157 | [-0.1269, -0.1039] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | rbf_cv | rad-dino | 20 | -0.0007 | [-0.0017, +0.0002] | 9/20 | 0.2184 | 1.0000 |
| pqk_tfi2_rule_med | rbf_cv | rad-dino | 20 | -0.0034 | [-0.0057, -0.0011] | 6/20 | 0.0306 | 0.6435 |
| pqk_tfi3_b1_med | rbf_cv | rad-dino | 20 | -0.1763 | [-0.1905, -0.1631] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | rbf_cv | rad-dino | 20 | -0.0007 | [-0.0016, +0.0002] | 8/20 | 0.2203 | 1.0000 |
| pqk_tfi3_rule_med | rbf_cv | rad-dino | 20 | -0.0129 | [-0.0163, -0.0093] | 1/20 | 0.0001 | 0.0016 |

## Contrasts on F1 at the default threshold, pooled over q = 64, 128, 256 (per-seed mean of the three cells)

| method | minus | encoder | seeds | mean delta | 90% CI | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| fid_tfi2_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5743, -0.5504] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5744, -0.5497] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0055 | [-0.0104, -0.0010] | 5/20 | 0.0767 | 1.0000 |
| fid_tfi2_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5743, -0.5503] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5745, -0.5501] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5743, -0.5503] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5739, -0.5503] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | bar of each cell | medsiglip-448-v2 | 20 | -0.0091 | [-0.0168, -0.0019] | 6/20 | 0.0577 | 1.0000 |
| fid_tfi3_rule | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5743, -0.5502] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | bar of each cell | medsiglip-448-v2 | 20 | -0.5623 | [-0.5741, -0.5498] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.1030 | [-0.1200, -0.0846] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0100 | [-0.0183, -0.0028] | 8/20 | 0.0467 | 1.0000 |
| pqk_tfi2_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0075 | [-0.0133, -0.0015] | 8/20 | 0.0605 | 1.0000 |
| pqk_tfi3_b1_med | bar of each cell | medsiglip-448-v2 | 20 | -0.1370 | [-0.1526, -0.1215] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | bar of each cell | medsiglip-448-v2 | 20 | -0.0103 | [-0.0187, -0.0029] | 8/20 | 0.0425 | 0.9766 |
| pqk_tfi3_rule_med | bar of each cell | medsiglip-448-v2 | 20 | -0.0206 | [-0.0290, -0.0117] | 4/20 | 0.0014 | 0.0400 |
| fid_tfi2_b1 | bar of each cell | rad-dino | 20 | -0.5681 | [-0.5810, -0.5568] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | bar of each cell | rad-dino | 20 | -0.5681 | [-0.5810, -0.5563] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | bar of each cell | rad-dino | 20 | +0.0003 | [-0.0042, +0.0048] | 11/20 | 0.9040 | 1.0000 |
| fid_tfi2_rule | bar of each cell | rad-dino | 20 | -0.5663 | [-0.5786, -0.5551] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | bar of each cell | rad-dino | 20 | -0.5654 | [-0.5780, -0.5542] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | bar of each cell | rad-dino | 20 | -0.5681 | [-0.5807, -0.5567] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | bar of each cell | rad-dino | 20 | -0.5681 | [-0.5808, -0.5565] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | bar of each cell | rad-dino | 20 | -0.0076 | [-0.0134, -0.0022] | 6/20 | 0.0366 | 0.9439 |
| fid_tfi3_rule | bar of each cell | rad-dino | 20 | -0.5677 | [-0.5801, -0.5563] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | bar of each cell | rad-dino | 20 | -0.5663 | [-0.5789, -0.5552] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | bar of each cell | rad-dino | 20 | -0.1009 | [-0.1127, -0.0887] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | bar of each cell | rad-dino | 20 | -0.0071 | [-0.0114, -0.0029] | 5/20 | 0.0162 | 0.4381 |
| pqk_tfi2_rule_med | bar of each cell | rad-dino | 20 | -0.0011 | [-0.0049, +0.0028] | 9/20 | 0.6604 | 1.0000 |
| pqk_tfi3_b1_med | bar of each cell | rad-dino | 20 | -0.1539 | [-0.1695, -0.1390] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | bar of each cell | rad-dino | 20 | -0.0057 | [-0.0099, -0.0017] | 5/20 | 0.0363 | 0.9439 |
| pqk_tfi3_rule_med | bar of each cell | rad-dino | 20 | -0.0071 | [-0.0130, -0.0007] | 5/20 | 0.0799 | 1.0000 |
| pqk_tfi2_cvgrid | fid_tfi2_cv | medsiglip-448-v2 | 20 | -0.0045 | [-0.0124, +0.0018] | 7/20 | 0.3863 | 1.0000 |
| pqk_tfi3_cvgrid | fid_tfi3_cv | medsiglip-448-v2 | 20 | -0.0013 | [-0.0089, +0.0049] | 13/20 | 0.8592 | 1.0000 |
| pqk_tfi2_cvgrid | fid_tfi2_cv | rad-dino | 20 | -0.0074 | [-0.0139, -0.0012] | 9/20 | 0.0719 | 1.0000 |
| pqk_tfi3_cvgrid | fid_tfi3_cv | rad-dino | 20 | +0.0019 | [-0.0035, +0.0071] | 11/20 | 0.5781 | 1.0000 |
| pqk_tfi2_b1_med | fid_tfi2_b1_exp | medsiglip-448-v2 | 20 | +0.4594 | [+0.4404, +0.4788] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi2_rule_med | fid_tfi2_rule_exp | medsiglip-448-v2 | 20 | +0.5548 | [+0.5404, +0.5690] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_b1_med | fid_tfi3_b1_exp | medsiglip-448-v2 | 20 | +0.4253 | [+0.4062, +0.4434] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_rule_med | fid_tfi3_rule_exp | medsiglip-448-v2 | 20 | +0.5417 | [+0.5273, +0.5550] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | fid_tfi2_b1_exp | rad-dino | 20 | +0.4673 | [+0.4529, +0.4826] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi2_rule_med | fid_tfi2_rule_exp | rad-dino | 20 | +0.5644 | [+0.5538, +0.5757] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_b1_med | fid_tfi3_b1_exp | rad-dino | 20 | +0.4142 | [+0.4040, +0.4245] | 20/20 | 0.0000 | 0.0001 |
| pqk_tfi3_rule_med | fid_tfi3_rule_exp | rad-dino | 20 | +0.5592 | [+0.5475, +0.5713] | 20/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1 | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5678, -0.5381] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5677, -0.5381] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | rbf_cv | medsiglip-448-v2 | 20 | +0.0034 | [-0.0026, +0.0102] | 11/20 | 0.4281 | 1.0000 |
| fid_tfi2_rule | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5682, -0.5380] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5679, -0.5388] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5678, -0.5383] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5681, -0.5384] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | rbf_cv | medsiglip-448-v2 | 20 | -0.0002 | [-0.0050, +0.0048] | 10/20 | 0.9552 | 1.0000 |
| fid_tfi3_rule | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5681, -0.5382] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | rbf_cv | medsiglip-448-v2 | 20 | -0.5534 | [-0.5685, -0.5381] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0941 | [-0.1120, -0.0765] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0011 | [-0.0079, +0.0057] | 11/20 | 0.7909 | 1.0000 |
| pqk_tfi2_rule_med | rbf_cv | medsiglip-448-v2 | 20 | +0.0014 | [-0.0052, +0.0088] | 8/20 | 0.7653 | 1.0000 |
| pqk_tfi3_b1_med | rbf_cv | medsiglip-448-v2 | 20 | -0.1281 | [-0.1443, -0.1124] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | rbf_cv | medsiglip-448-v2 | 20 | -0.0014 | [-0.0080, +0.0054] | 10/20 | 0.7333 | 1.0000 |
| pqk_tfi3_rule_med | rbf_cv | medsiglip-448-v2 | 20 | -0.0117 | [-0.0200, -0.0031] | 6/20 | 0.0371 | 0.9439 |
| fid_tfi2_b1 | rbf_cv | rad-dino | 20 | -0.5655 | [-0.5785, -0.5538] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_b1_exp | rbf_cv | rad-dino | 20 | -0.5655 | [-0.5789, -0.5540] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_cv | rbf_cv | rad-dino | 20 | +0.0029 | [-0.0013, +0.0071] | 14/20 | 0.2694 | 1.0000 |
| fid_tfi2_rule | rbf_cv | rad-dino | 20 | -0.5637 | [-0.5768, -0.5525] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi2_rule_exp | rbf_cv | rad-dino | 20 | -0.5628 | [-0.5759, -0.5515] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1 | rbf_cv | rad-dino | 20 | -0.5655 | [-0.5788, -0.5537] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_b1_exp | rbf_cv | rad-dino | 20 | -0.5655 | [-0.5781, -0.5537] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_cv | rbf_cv | rad-dino | 20 | -0.0050 | [-0.0104, -0.0003] | 7/20 | 0.1302 | 1.0000 |
| fid_tfi3_rule | rbf_cv | rad-dino | 20 | -0.5651 | [-0.5781, -0.5538] | 0/20 | 0.0000 | 0.0001 |
| fid_tfi3_rule_exp | rbf_cv | rad-dino | 20 | -0.5637 | [-0.5765, -0.5521] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_b1_med | rbf_cv | rad-dino | 20 | -0.0983 | [-0.1110, -0.0852] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi2_cvgrid | rbf_cv | rad-dino | 20 | -0.0045 | [-0.0087, -0.0006] | 7/20 | 0.0928 | 1.0000 |
| pqk_tfi2_rule_med | rbf_cv | rad-dino | 20 | +0.0015 | [-0.0030, +0.0062] | 10/20 | 0.6005 | 1.0000 |
| pqk_tfi3_b1_med | rbf_cv | rad-dino | 20 | -0.1513 | [-0.1667, -0.1354] | 0/20 | 0.0000 | 0.0001 |
| pqk_tfi3_cvgrid | rbf_cv | rad-dino | 20 | -0.0032 | [-0.0074, +0.0013] | 7/20 | 0.2592 | 1.0000 |
| pqk_tfi3_rule_med | rbf_cv | rad-dino | 20 | -0.0045 | [-0.0111, +0.0025] | 7/20 | 0.2920 | 1.0000 |

## medsiglip-448-v2, q = 64 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| fid_tfi3_cv | 0.751 | 0.568 |
| rbf_cv | 0.751 | 0.568 |
| pqk_tfi2_cvgrid | 0.750 | 0.569 |
| fid_tfi2_cv | 0.750 | 0.568 |
| pqk_tfi3_cvgrid | 0.750 | 0.568 |
| linear | 0.749 | 0.572 |
| rbf_scale | 0.749 | 0.564 |
| pqk_tfi2_rule_med | 0.736 | 0.553 |
| pqk_tfi3_rule_med | 0.711 | 0.528 |
| fid_tfi2_rule_exp | 0.659 | 0.000 |
| fid_tfi2_rule | 0.659 | 0.000 |
| pqk_tfi2_b1_med | 0.648 | 0.475 |
| fid_tfi3_rule | 0.619 | 0.000 |
| fid_tfi3_rule_exp | 0.619 | 0.000 |
| pqk_tfi3_b1_med | 0.607 | 0.446 |
| fid_tfi2_b1 | 0.574 | 0.000 |
| fid_tfi2_b1_exp | 0.562 | 0.000 |
| fid_tfi3_b1 | 0.526 | 0.000 |
| fid_tfi3_b1_exp | 0.507 | 0.000 |

## medsiglip-448-v2, q = 128 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| fid_tfi2_cv | 0.746 | 0.555 |
| rbf_cv | 0.746 | 0.556 |
| fid_tfi3_cv | 0.746 | 0.563 |
| rbf_scale | 0.745 | 0.556 |
| pqk_tfi2_cvgrid | 0.745 | 0.559 |
| pqk_tfi3_cvgrid | 0.745 | 0.559 |
| pqk_tfi2_rule_med | 0.740 | 0.563 |
| linear | 0.740 | 0.563 |
| pqk_tfi3_rule_med | 0.730 | 0.550 |
| fid_tfi2_rule_exp | 0.674 | 0.000 |
| fid_tfi2_rule | 0.673 | 0.000 |
| pqk_tfi2_b1_med | 0.637 | 0.460 |
| fid_tfi3_rule | 0.621 | 0.000 |
| fid_tfi3_rule_exp | 0.620 | 0.000 |
| pqk_tfi3_b1_med | 0.591 | 0.417 |
| fid_tfi2_b1 | 0.500 | 0.000 |
| fid_tfi2_b1_exp | 0.500 | 0.000 |
| fid_tfi3_b1 | 0.500 | 0.000 |
| fid_tfi3_b1_exp | 0.500 | 0.000 |

## medsiglip-448-v2, q = 256 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| fid_tfi2_cv | 0.734 | 0.547 |
| pqk_tfi3_cvgrid | 0.733 | 0.528 |
| pqk_tfi2_cvgrid | 0.733 | 0.529 |
| pqk_tfi2_rule_med | 0.733 | 0.549 |
| rbf_scale | 0.732 | 0.530 |
| rbf_cv | 0.730 | 0.536 |
| fid_tfi3_cv | 0.730 | 0.529 |
| pqk_tfi3_rule_med | 0.730 | 0.546 |
| linear | 0.726 | 0.551 |
| fid_tfi2_rule | 0.637 | 0.000 |
| fid_tfi2_rule_exp | 0.637 | 0.000 |
| pqk_tfi2_b1_med | 0.630 | 0.443 |
| fid_tfi3_rule_exp | 0.617 | 0.000 |
| fid_tfi3_rule | 0.617 | 0.000 |
| pqk_tfi3_b1_med | 0.585 | 0.413 |
| fid_tfi2_b1_exp | 0.500 | 0.000 |
| fid_tfi2_b1 | 0.500 | 0.000 |
| fid_tfi3_b1 | 0.500 | 0.000 |
| fid_tfi3_b1_exp | 0.500 | 0.000 |

## rad-dino, q = 64 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| rbf_scale | 0.755 | 0.579 |
| pqk_tfi2_cvgrid | 0.755 | 0.572 |
| pqk_tfi3_cvgrid | 0.755 | 0.572 |
| rbf_cv | 0.755 | 0.575 |
| fid_tfi3_cv | 0.754 | 0.576 |
| fid_tfi2_cv | 0.752 | 0.577 |
| linear | 0.749 | 0.574 |
| pqk_tfi2_rule_med | 0.748 | 0.575 |
| pqk_tfi3_rule_med | 0.727 | 0.555 |
| fid_tfi2_rule_exp | 0.657 | 0.003 |
| fid_tfi2_rule | 0.657 | 0.003 |
| pqk_tfi2_b1_med | 0.649 | 0.480 |
| fid_tfi3_rule | 0.612 | 0.001 |
| fid_tfi3_rule_exp | 0.612 | 0.003 |
| pqk_tfi3_b1_med | 0.584 | 0.427 |
| fid_tfi2_b1 | 0.572 | 0.000 |
| fid_tfi2_b1_exp | 0.566 | 0.000 |
| fid_tfi3_b1 | 0.525 | 0.000 |
| fid_tfi3_b1_exp | 0.505 | 0.000 |

## rad-dino, q = 128 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| fid_tfi3_cv | 0.749 | 0.562 |
| rbf_scale | 0.749 | 0.567 |
| fid_tfi2_cv | 0.749 | 0.568 |
| rbf_cv | 0.749 | 0.563 |
| pqk_tfi2_cvgrid | 0.748 | 0.566 |
| pqk_tfi3_cvgrid | 0.748 | 0.565 |
| pqk_tfi2_rule_med | 0.746 | 0.565 |
| linear | 0.742 | 0.561 |
| pqk_tfi3_rule_med | 0.740 | 0.563 |
| fid_tfi2_rule_exp | 0.664 | 0.003 |
| fid_tfi2_rule | 0.664 | 0.003 |
| pqk_tfi2_b1_med | 0.633 | 0.473 |
| fid_tfi3_rule | 0.609 | 0.000 |
| fid_tfi3_rule_exp | 0.609 | 0.003 |
| pqk_tfi3_b1_med | 0.577 | 0.418 |
| fid_tfi3_b1_exp | 0.501 | 0.000 |
| fid_tfi3_b1 | 0.500 | 0.000 |
| fid_tfi2_b1_exp | 0.500 | 0.000 |
| fid_tfi2_b1 | 0.500 | 0.000 |

## rad-dino, q = 256 (20 seeds)

| method | mean AUC | mean F1 |
|---|---|---|
| rbf_scale | 0.744 | 0.551 |
| pqk_tfi2_rule_med | 0.743 | 0.562 |
| fid_tfi2_cv | 0.743 | 0.560 |
| rbf_cv | 0.743 | 0.558 |
| fid_tfi3_cv | 0.742 | 0.544 |
| pqk_tfi3_cvgrid | 0.741 | 0.549 |
| pqk_tfi3_rule_med | 0.741 | 0.565 |
| pqk_tfi2_cvgrid | 0.741 | 0.545 |
| linear | 0.737 | 0.556 |
| fid_tfi2_rule | 0.661 | 0.000 |
| fid_tfi2_rule_exp | 0.661 | 0.003 |
| fid_tfi3_rule | 0.626 | 0.000 |
| fid_tfi3_rule_exp | 0.626 | 0.000 |
| pqk_tfi2_b1_med | 0.617 | 0.449 |
| pqk_tfi3_b1_med | 0.557 | 0.398 |
| fid_tfi2_b1 | 0.500 | 0.000 |
| fid_tfi2_b1_exp | 0.500 | 0.000 |
| fid_tfi3_b1 | 0.500 | 0.000 |
| fid_tfi3_b1_exp | 0.500 | 0.000 |

## Decision rule of RUNBOOK.md row F1, applied mechanically

Verdict: **not ahead of the tuned RBF: no (circuit, kernel, encoder) cell above +0.002 AUC (largest +0.0009, largest upper end +0.0019); the discarded weight is at most 0.0e+00**.
