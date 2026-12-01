# Bands A, B, C and tuned quantum arm on 18 patient-disjoint pool subsets (summary)

Outcome (post hoc, primary arm `train_only`, test F1, 11 primary families): **PARTLY** (9 of 11 match stored seeds 0 to 9).

Partition check: 42837 unique pool patients, 18 subsets of 2370 (42660 assigned, 177 unused), max pairwise patient overlap = 0.

## Changed primary families (train_only, F1)

| family | holm_group | disjoint_verdict | stored_s0_9_verdict | stored_s10_19_verdict | mean_delta | boot_lo90 | boot_hi90 | p_holm |
|---|---|---|---|---|---|---|---|---|
| D-b1 | TunedQ_head | ahead | not separated | not separated | +0.0034 | +0.0014 | +0.0055 | 0.0203 |
| T-rbf | TunedQ_head | ahead | behind | not separated | +0.0017 | +0.0008 | +0.0026 | 0.0203 |

## Family level: train_only, f1

| holm_group | family | primary_11 | n_cells | mean_first | mean_second | mean_delta | wins | losses | p_signflip_two_sided | p_holm | boot_lo90 | boot_hi90 | verdict | stored_s0_9_f1_verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BandA | A | True | 22 | 0.2802 | 0.1314 | +0.1489 | 18 | 0 | 0.0000 | 0.0000 | +0.1324 | +0.1662 | ahead | ahead |
| BandA_desc | A-rbf | False | 22 | 0.2802 | 0.3267 | -0.0465 | 0 | 18 | 0.0000 | 0.0000 | -0.0508 | -0.0421 | behind | behind |
| BandB | B1 | True | 22 | 0.5413 | 0.5402 | +0.0011 | 8 | 10 | 0.6277 | 1.0000 | -0.0025 | +0.0046 | not separated | not separated |
| BandB | B2 | True | 22 | 0.5413 | 0.5409 | +0.0004 | 10 | 8 | 0.7064 | 1.0000 | -0.0013 | +0.0020 | not separated | not separated |
| BandB | B3 | True | 22 | 0.5413 | 0.5430 | -0.0017 | 5 | 13 | 0.1796 | 0.8982 | -0.0037 | +0.0003 | not separated | not separated |
| BandB | B4 | True | 22 | 0.5391 | 0.5402 | -0.0011 | 7 | 11 | 0.3410 | 1.0000 | -0.0030 | +0.0007 | not separated | not separated |
| BandB | B5 | True | 22 | 0.5391 | 0.5409 | -0.0019 | 11 | 7 | 0.4316 | 1.0000 | -0.0055 | +0.0018 | not separated | not separated |
| BandB | B6 | True | 22 | 0.5391 | 0.5430 | -0.0040 | 4 | 14 | 0.0288 | 0.1728 | -0.0066 | -0.0014 | not separated | not separated |
| BandC | C-pca | False | 12 | 0.5439 | 0.5415 | +0.0024 | 10 | 8 | 0.2639 | 0.2639 | -0.0008 | +0.0059 | not separated | not separated |
| BandC | C-full | False | 12 | 0.5439 | 0.5737 | -0.0298 | 1 | 17 | 0.0000 | 0.0001 | -0.0372 | -0.0225 | behind | behind |
| BandC | C-pooled | True | 12 | 0.5439 | 0.5712 | -0.0273 | 2 | 16 | 0.0001 | 0.0001 | -0.0349 | -0.0198 | behind | behind |
| TunedQ_head | D-b1 | True | 22 | 0.5447 | 0.5413 | +0.0034 | 15 | 3 | 0.0180 | 0.0203 | +0.0014 | +0.0055 | ahead | not separated |
| TunedQ_head | T-rbf | True | 22 | 0.5447 | 0.5430 | +0.0017 | 14 | 4 | 0.0102 | 0.0203 | +0.0008 | +0.0026 | ahead | behind |
| TunedQ_head | T-pool | True | 22 | 0.5447 | 0.5725 | -0.0278 | 1 | 17 | 0.0000 | 0.0001 | -0.0347 | -0.0207 | behind | behind |
| TunedQ_sec | T-pca | False | 22 | 0.5447 | 0.5421 | +0.0026 | 12 | 6 | 0.0193 | 0.0772 | +0.0010 | +0.0042 | not separated | not separated |
| TunedQ_sec | T-full | False | 22 | 0.5447 | 0.5737 | -0.0290 | 2 | 16 | 0.0000 | 0.0004 | -0.0361 | -0.0222 | behind | behind |
| TunedQ_sec | D-b025 | False | 22 | 0.5447 | 0.5391 | +0.0056 | 14 | 4 | 0.0048 | 0.0241 | +0.0030 | +0.0083 | ahead | not separated |
| TunedQ_sec | U-rbf | False | 22 | 0.5413 | 0.5430 | -0.0017 | 5 | 13 | 0.1796 | 0.1796 | -0.0037 | +0.0003 | not separated | not separated |
| TunedQ_sec | U-pool | False | 22 | 0.5413 | 0.5725 | -0.0312 | 1 | 17 | 0.0000 | 0.0002 | -0.0389 | -0.0237 | behind | behind |
| TunedQ_sec | U025-rbf | False | 22 | 0.5391 | 0.5430 | -0.0040 | 4 | 14 | 0.0288 | 0.0864 | -0.0066 | -0.0014 | not separated | not separated |
| TunedQ_sec | U025-pool | False | 22 | 0.5391 | 0.5725 | -0.0334 | 1 | 17 | 0.0000 | 0.0002 | -0.0416 | -0.0255 | behind | behind |
| TunedQ_sec | Tb-rbf | False | 22 | 0.5448 | 0.5430 | +0.0017 | 14 | 4 | 0.0299 | 0.0864 | +0.0006 | +0.0029 | not separated | not separated |
| TunedQ_sec | T-pool-6 | False | 6 | 0.5448 | 0.5712 | -0.0264 | 2 | 16 | 0.0001 | 0.0004 | -0.0337 | -0.0192 | behind | behind |
| TunedQ_sec | U-pool-6 | False | 6 | 0.5441 | 0.5712 | -0.0271 | 2 | 16 | 0.0001 | 0.0005 | -0.0349 | -0.0195 | behind | behind |

## Family level: train_only, auc

| holm_group | family | primary_11 | n_cells | mean_first | mean_second | mean_delta | wins | losses | p_signflip_two_sided | p_holm | boot_lo90 | boot_hi90 | verdict | stored_s0_9_f1_verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BandA | A | True | 22 | 0.6785 | 0.6662 | +0.0123 | 12 | 6 | 0.0086 | 0.0086 | +0.0052 | +0.0191 | ahead | ahead |
| BandA_desc | A-rbf | False | 22 | 0.6785 | 0.6765 | +0.0020 | 14 | 4 | 0.2570 | 0.2570 | -0.0008 | +0.0046 | not separated | behind |
| BandB | B1 | True | 22 | 0.6999 | 0.7013 | -0.0014 | 9 | 9 | 0.4512 | 1.0000 | -0.0047 | +0.0014 | not separated | not separated |
| BandB | B2 | True | 22 | 0.6999 | 0.6985 | +0.0014 | 13 | 5 | 0.0214 | 0.1282 | +0.0005 | +0.0022 | not separated | not separated |
| BandB | B3 | True | 22 | 0.6999 | 0.7012 | -0.0013 | 7 | 11 | 0.2071 | 0.9789 | -0.0030 | +0.0003 | not separated | not separated |
| BandB | B4 | True | 22 | 0.7010 | 0.7013 | -0.0003 | 5 | 13 | 0.6777 | 1.0000 | -0.0013 | +0.0008 | not separated | not separated |
| BandB | B5 | True | 22 | 0.7010 | 0.6985 | +0.0025 | 11 | 7 | 0.1958 | 0.9789 | -0.0004 | +0.0056 | not separated | not separated |
| BandB | B6 | True | 22 | 0.7010 | 0.7012 | -0.0001 | 10 | 8 | 0.8919 | 1.0000 | -0.0017 | +0.0015 | not separated | not separated |
| BandC | C-pca | False | 12 | 0.7036 | 0.7025 | +0.0010 | 9 | 9 | 0.3260 | 0.3260 | -0.0006 | +0.0027 | not separated | not separated |
| BandC | C-full | False | 12 | 0.7036 | 0.7425 | -0.0390 | 0 | 18 | 0.0000 | 0.0000 | -0.0465 | -0.0318 | behind | behind |
| BandC | C-pooled | True | 12 | 0.7036 | 0.7398 | -0.0362 | 0 | 18 | 0.0000 | 0.0000 | -0.0439 | -0.0293 | behind | behind |
| TunedQ_head | D-b1 | True | 22 | 0.7019 | 0.6999 | +0.0020 | 12 | 6 | 0.0584 | 0.0957 | +0.0005 | +0.0037 | not separated | not separated |
| TunedQ_head | T-rbf | True | 22 | 0.7019 | 0.7012 | +0.0007 | 14 | 4 | 0.0479 | 0.0957 | +0.0002 | +0.0012 | not separated | behind |
| TunedQ_head | T-pool | True | 22 | 0.7019 | 0.7404 | -0.0385 | 0 | 18 | 0.0000 | 0.0000 | -0.0459 | -0.0316 | behind | behind |
| TunedQ_sec | T-pca | False | 22 | 0.7019 | 0.7009 | +0.0009 | 12 | 6 | 0.1062 | 0.5310 | +0.0000 | +0.0018 | not separated | not separated |
| TunedQ_sec | T-full | False | 22 | 0.7019 | 0.7425 | -0.0406 | 0 | 18 | 0.0000 | 0.0001 | -0.0479 | -0.0335 | behind | behind |
| TunedQ_sec | D-b025 | False | 22 | 0.7019 | 0.7010 | +0.0008 | 8 | 10 | 0.4165 | 1.0000 | -0.0008 | +0.0024 | not separated | not separated |
| TunedQ_sec | U-rbf | False | 22 | 0.6999 | 0.7012 | -0.0013 | 7 | 11 | 0.2071 | 0.8283 | -0.0030 | +0.0003 | not separated | not separated |
| TunedQ_sec | U-pool | False | 22 | 0.6999 | 0.7404 | -0.0406 | 0 | 18 | 0.0000 | 0.0001 | -0.0477 | -0.0338 | behind | behind |
| TunedQ_sec | U025-rbf | False | 22 | 0.7010 | 0.7012 | -0.0001 | 10 | 8 | 0.8919 | 1.0000 | -0.0017 | +0.0015 | not separated | not separated |
| TunedQ_sec | U025-pool | False | 22 | 0.7010 | 0.7404 | -0.0394 | 0 | 18 | 0.0000 | 0.0001 | -0.0476 | -0.0316 | behind | behind |
| TunedQ_sec | Tb-rbf | False | 22 | 0.7015 | 0.7012 | +0.0003 | 11 | 7 | 0.3690 | 1.0000 | -0.0003 | +0.0009 | not separated | not separated |
| TunedQ_sec | T-pool-6 | False | 6 | 0.7057 | 0.7398 | -0.0341 | 0 | 18 | 0.0000 | 0.0001 | -0.0419 | -0.0271 | behind | behind |
| TunedQ_sec | U-pool-6 | False | 6 | 0.7020 | 0.7398 | -0.0378 | 0 | 18 | 0.0000 | 0.0001 | -0.0452 | -0.0309 | behind | behind |

## Family level: transductive, f1

| holm_group | family | primary_11 | n_cells | mean_first | mean_second | mean_delta | wins | losses | p_signflip_two_sided | p_holm | boot_lo90 | boot_hi90 | verdict | stored_s0_9_f1_verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BandA | A | True | 22 | 0.2803 | 0.1310 | +0.1493 | 18 | 0 | 0.0000 | 0.0000 | +0.1328 | +0.1667 | ahead | ahead |
| BandA_desc | A-rbf | False | 22 | 0.2803 | 0.3267 | -0.0463 | 0 | 18 | 0.0000 | 0.0000 | -0.0505 | -0.0422 | behind | behind |
| BandB | B1 | True | 22 | 0.5414 | 0.5402 | +0.0012 | 8 | 10 | 0.5947 | 1.0000 | -0.0024 | +0.0047 | not separated | not separated |
| BandB | B2 | True | 22 | 0.5414 | 0.5412 | +0.0002 | 9 | 9 | 0.8349 | 1.0000 | -0.0014 | +0.0018 | not separated | not separated |
| BandB | B3 | True | 22 | 0.5414 | 0.5428 | -0.0014 | 6 | 12 | 0.2921 | 1.0000 | -0.0034 | +0.0007 | not separated | not separated |
| BandB | B4 | True | 22 | 0.5390 | 0.5402 | -0.0012 | 6 | 12 | 0.3058 | 1.0000 | -0.0030 | +0.0006 | not separated | not separated |
| BandB | B5 | True | 22 | 0.5390 | 0.5412 | -0.0022 | 9 | 9 | 0.3584 | 1.0000 | -0.0058 | +0.0015 | not separated | not separated |
| BandB | B6 | True | 22 | 0.5390 | 0.5428 | -0.0038 | 6 | 12 | 0.0335 | 0.2012 | -0.0062 | -0.0013 | not separated | not separated |
| BandC | C-pca | False | 12 | 0.5443 | 0.5435 | +0.0008 | 9 | 9 | 0.7250 | 0.7250 | -0.0026 | +0.0045 | not separated | not separated |
| BandC | C-full | False | 12 | 0.5443 | 0.5737 | -0.0294 | 1 | 17 | 0.0000 | 0.0001 | -0.0368 | -0.0221 | behind | behind |
| BandC | C-pooled | True | 12 | 0.5443 | 0.5704 | -0.0261 | 2 | 16 | 0.0001 | 0.0002 | -0.0338 | -0.0186 | behind | behind |
| TunedQ_head | D-b1 | True | 22 | 0.5445 | 0.5414 | +0.0031 | 14 | 4 | 0.0341 | 0.0342 | +0.0010 | +0.0053 | ahead | not separated |
| TunedQ_head | T-rbf | True | 22 | 0.5445 | 0.5428 | +0.0018 | 15 | 3 | 0.0171 | 0.0342 | +0.0007 | +0.0028 | ahead | behind |
| TunedQ_head | T-pool | True | 22 | 0.5445 | 0.5722 | -0.0277 | 1 | 17 | 0.0000 | 0.0001 | -0.0348 | -0.0207 | behind | behind |
| TunedQ_sec | T-pca | False | 22 | 0.5445 | 0.5419 | +0.0026 | 14 | 4 | 0.0416 | 0.1341 | +0.0007 | +0.0046 | not separated | not separated |
| TunedQ_sec | T-full | False | 22 | 0.5445 | 0.5737 | -0.0292 | 2 | 16 | 0.0000 | 0.0004 | -0.0364 | -0.0222 | behind | behind |
| TunedQ_sec | D-b025 | False | 22 | 0.5445 | 0.5390 | +0.0055 | 14 | 4 | 0.0104 | 0.0521 | +0.0026 | +0.0085 | not separated | not separated |
| TunedQ_sec | U-rbf | False | 22 | 0.5414 | 0.5428 | -0.0014 | 6 | 12 | 0.2921 | 0.2921 | -0.0034 | +0.0007 | not separated | not separated |
| TunedQ_sec | U-pool | False | 22 | 0.5414 | 0.5722 | -0.0309 | 1 | 17 | 0.0000 | 0.0002 | -0.0385 | -0.0235 | behind | behind |
| TunedQ_sec | U025-rbf | False | 22 | 0.5390 | 0.5428 | -0.0038 | 6 | 12 | 0.0335 | 0.1341 | -0.0062 | -0.0013 | not separated | not separated |
| TunedQ_sec | U025-pool | False | 22 | 0.5390 | 0.5722 | -0.0333 | 1 | 17 | 0.0000 | 0.0002 | -0.0414 | -0.0253 | behind | behind |
| TunedQ_sec | Tb-rbf | False | 22 | 0.5445 | 0.5428 | +0.0017 | 12 | 6 | 0.0414 | 0.1341 | +0.0005 | +0.0030 | not separated | not separated |
| TunedQ_sec | T-pool-6 | False | 6 | 0.5450 | 0.5704 | -0.0254 | 2 | 16 | 0.0001 | 0.0004 | -0.0326 | -0.0183 | behind | behind |
| TunedQ_sec | U-pool-6 | False | 6 | 0.5446 | 0.5704 | -0.0258 | 2 | 16 | 0.0001 | 0.0007 | -0.0335 | -0.0183 | behind | behind |

## Family level: transductive, auc

| holm_group | family | primary_11 | n_cells | mean_first | mean_second | mean_delta | wins | losses | p_signflip_two_sided | p_holm | boot_lo90 | boot_hi90 | verdict | stored_s0_9_f1_verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BandA | A | True | 22 | 0.6786 | 0.6603 | +0.0182 | 15 | 3 | 0.0028 | 0.0028 | +0.0090 | +0.0283 | ahead | ahead |
| BandA_desc | A-rbf | False | 22 | 0.6786 | 0.6765 | +0.0021 | 14 | 4 | 0.2452 | 0.2452 | -0.0007 | +0.0047 | not separated | behind |
| BandB | B1 | True | 22 | 0.6999 | 0.7013 | -0.0014 | 9 | 9 | 0.4563 | 1.0000 | -0.0046 | +0.0014 | not separated | not separated |
| BandB | B2 | True | 22 | 0.6999 | 0.6985 | +0.0014 | 13 | 5 | 0.0173 | 0.1037 | +0.0005 | +0.0022 | not separated | not separated |
| BandB | B3 | True | 22 | 0.6999 | 0.7010 | -0.0012 | 7 | 11 | 0.2537 | 1.0000 | -0.0028 | +0.0004 | not separated | not separated |
| BandB | B4 | True | 22 | 0.7010 | 0.7013 | -0.0003 | 5 | 13 | 0.6614 | 1.0000 | -0.0013 | +0.0008 | not separated | not separated |
| BandB | B5 | True | 22 | 0.7010 | 0.6985 | +0.0025 | 11 | 7 | 0.1956 | 0.9779 | -0.0004 | +0.0056 | not separated | not separated |
| BandB | B6 | True | 22 | 0.7010 | 0.7010 | -0.0000 | 10 | 8 | 0.9776 | 1.0000 | -0.0016 | +0.0016 | not separated | not separated |
| BandC | C-pca | False | 12 | 0.7036 | 0.7039 | -0.0003 | 7 | 11 | 0.7687 | 0.7687 | -0.0021 | +0.0014 | not separated | not separated |
| BandC | C-full | False | 12 | 0.7036 | 0.7425 | -0.0389 | 0 | 18 | 0.0000 | 0.0000 | -0.0465 | -0.0318 | behind | behind |
| BandC | C-pooled | True | 12 | 0.7036 | 0.7396 | -0.0360 | 0 | 18 | 0.0000 | 0.0000 | -0.0437 | -0.0291 | behind | behind |
| TunedQ_head | D-b1 | True | 22 | 0.7020 | 0.6999 | +0.0021 | 12 | 6 | 0.0483 | 0.0483 | +0.0006 | +0.0037 | ahead | not separated |
| TunedQ_head | T-rbf | True | 22 | 0.7020 | 0.7010 | +0.0009 | 14 | 4 | 0.0051 | 0.0103 | +0.0005 | +0.0014 | ahead | behind |
| TunedQ_head | T-pool | True | 22 | 0.7020 | 0.7404 | -0.0385 | 0 | 18 | 0.0000 | 0.0000 | -0.0459 | -0.0314 | behind | behind |
| TunedQ_sec | T-pca | False | 22 | 0.7020 | 0.7012 | +0.0008 | 13 | 5 | 0.1965 | 0.9826 | -0.0002 | +0.0017 | not separated | not separated |
| TunedQ_sec | T-full | False | 22 | 0.7020 | 0.7425 | -0.0405 | 0 | 18 | 0.0000 | 0.0001 | -0.0479 | -0.0334 | behind | behind |
| TunedQ_sec | D-b025 | False | 22 | 0.7020 | 0.7010 | +0.0010 | 8 | 10 | 0.3515 | 1.0000 | -0.0007 | +0.0026 | not separated | not separated |
| TunedQ_sec | U-rbf | False | 22 | 0.6999 | 0.7010 | -0.0012 | 7 | 11 | 0.2537 | 1.0000 | -0.0028 | +0.0004 | not separated | not separated |
| TunedQ_sec | U-pool | False | 22 | 0.6999 | 0.7404 | -0.0405 | 0 | 18 | 0.0000 | 0.0001 | -0.0477 | -0.0338 | behind | behind |
| TunedQ_sec | U025-rbf | False | 22 | 0.7010 | 0.7010 | -0.0000 | 10 | 8 | 0.9776 | 1.0000 | -0.0016 | +0.0016 | not separated | not separated |
| TunedQ_sec | U025-pool | False | 22 | 0.7010 | 0.7404 | -0.0394 | 0 | 18 | 0.0000 | 0.0001 | -0.0476 | -0.0316 | behind | behind |
| TunedQ_sec | Tb-rbf | False | 22 | 0.7015 | 0.7010 | +0.0004 | 13 | 5 | 0.3422 | 1.0000 | -0.0003 | +0.0011 | not separated | not separated |
| TunedQ_sec | T-pool-6 | False | 6 | 0.7055 | 0.7396 | -0.0341 | 0 | 18 | 0.0000 | 0.0001 | -0.0420 | -0.0271 | behind | behind |
| TunedQ_sec | U-pool-6 | False | 6 | 0.7021 | 0.7396 | -0.0375 | 0 | 18 | 0.0000 | 0.0001 | -0.0449 | -0.0307 | behind | behind |

## Preprocessing comparison (train_only minus transductive)

| metric | family | train_only_delta | transductive_delta | diff_train_only_minus_transductive | boot_lo90 | boot_hi90 | p_signflip_two_sided | verdict_train_only | verdict_transductive | same_verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| f1 | A | +0.1489 | +0.1493 | -0.0004 | -0.0011 | +0.0001 | 0.2645 | ahead | ahead | True |
| f1 | A-rbf | -0.0465 | -0.0463 | -0.0001 | -0.0007 | +0.0005 | 0.7583 | behind | behind | True |
| f1 | B1 | +0.0011 | +0.0012 | -0.0001 | -0.0004 | +0.0002 | 0.5351 | not separated | not separated | True |
| f1 | B2 | +0.0004 | +0.0002 | +0.0002 | -0.0001 | +0.0005 | 0.4040 | not separated | not separated | True |
| f1 | B3 | -0.0017 | -0.0014 | -0.0004 | -0.0008 | +0.0000 | 0.1789 | not separated | not separated | True |
| f1 | B4 | -0.0011 | -0.0012 | +0.0000 | -0.0002 | +0.0003 | 0.7390 | not separated | not separated | True |
| f1 | B5 | -0.0019 | -0.0022 | +0.0003 | +0.0000 | +0.0007 | 0.1079 | not separated | not separated | True |
| f1 | B6 | -0.0040 | -0.0038 | -0.0002 | -0.0006 | +0.0002 | 0.4358 | not separated | not separated | True |
| f1 | C-pca | +0.0024 | +0.0008 | +0.0016 | -0.0003 | +0.0036 | 0.2016 | not separated | not separated | True |
| f1 | C-full | -0.0298 | -0.0294 | -0.0004 | -0.0006 | -0.0002 | 0.0219 | behind | behind | True |
| f1 | C-pooled | -0.0273 | -0.0261 | -0.0012 | -0.0022 | -0.0004 | 0.0369 | behind | behind | True |
| f1 | D-b1 | +0.0034 | +0.0031 | +0.0003 | -0.0004 | +0.0009 | 0.5266 | ahead | ahead | True |
| f1 | T-rbf | +0.0017 | +0.0018 | -0.0001 | -0.0009 | +0.0007 | 0.8595 | ahead | ahead | True |
| f1 | T-pool | -0.0278 | -0.0277 | -0.0000 | -0.0007 | +0.0005 | 0.9088 | behind | behind | True |
| f1 | T-pca | +0.0026 | +0.0026 | -0.0000 | -0.0008 | +0.0007 | 0.9547 | not separated | not separated | True |
| f1 | T-full | -0.0290 | -0.0292 | +0.0002 | -0.0004 | +0.0007 | 0.6405 | behind | behind | True |
| f1 | D-b025 | +0.0056 | +0.0055 | +0.0001 | -0.0006 | +0.0008 | 0.7940 | ahead | not separated | False |
| f1 | U-rbf | -0.0017 | -0.0014 | -0.0004 | -0.0008 | +0.0000 | 0.1789 | not separated | not separated | True |
| f1 | U-pool | -0.0312 | -0.0309 | -0.0003 | -0.0007 | +0.0001 | 0.2300 | behind | behind | True |
| f1 | U025-rbf | -0.0040 | -0.0038 | -0.0002 | -0.0006 | +0.0002 | 0.4358 | not separated | not separated | True |
| f1 | U025-pool | -0.0334 | -0.0333 | -0.0002 | -0.0005 | +0.0002 | 0.4755 | behind | behind | True |
| f1 | Tb-rbf | +0.0017 | +0.0017 | -0.0000 | -0.0007 | +0.0007 | 0.9879 | not separated | not separated | True |
| f1 | T-pool-6 | -0.0264 | -0.0254 | -0.0010 | -0.0024 | +0.0004 | 0.2669 | behind | behind | True |
| f1 | U-pool-6 | -0.0271 | -0.0258 | -0.0013 | -0.0024 | -0.0003 | 0.0443 | behind | behind | True |
| auc | A | +0.0123 | +0.0182 | -0.0060 | -0.0121 | -0.0003 | 0.1312 | ahead | ahead | True |
| auc | A-rbf | +0.0020 | +0.0021 | -0.0001 | -0.0002 | +0.0000 | 0.3673 | not separated | not separated | True |
| auc | B1 | -0.0014 | -0.0014 | -0.0000 | -0.0001 | +0.0000 | 0.4167 | not separated | not separated | True |
| auc | B2 | +0.0014 | +0.0014 | -0.0000 | -0.0001 | +0.0000 | 0.3363 | not separated | not separated | True |
| auc | B3 | -0.0013 | -0.0012 | -0.0002 | -0.0003 | +0.0000 | 0.1692 | not separated | not separated | True |
| auc | B4 | -0.0003 | -0.0003 | +0.0000 | -0.0000 | +0.0000 | 0.2922 | not separated | not separated | True |
| auc | B5 | +0.0025 | +0.0025 | +0.0000 | -0.0001 | +0.0001 | 0.7983 | not separated | not separated | True |
| auc | B6 | -0.0001 | -0.0000 | -0.0001 | -0.0003 | +0.0000 | 0.3069 | not separated | not separated | True |
| auc | C-pca | +0.0010 | -0.0003 | +0.0014 | +0.0004 | +0.0024 | 0.0276 | not separated | not separated | True |
| auc | C-full | -0.0390 | -0.0389 | -0.0000 | -0.0001 | +0.0000 | 0.6808 | behind | behind | True |
| auc | C-pooled | -0.0362 | -0.0360 | -0.0002 | -0.0005 | +0.0000 | 0.2049 | behind | behind | True |
| auc | D-b1 | +0.0020 | +0.0021 | -0.0001 | -0.0004 | +0.0002 | 0.7103 | not separated | ahead | False |
| auc | T-rbf | +0.0007 | +0.0009 | -0.0002 | -0.0006 | +0.0001 | 0.2740 | not separated | ahead | False |
| auc | T-pool | -0.0385 | -0.0385 | -0.0001 | -0.0004 | +0.0002 | 0.6115 | behind | behind | True |
| auc | T-pca | +0.0009 | +0.0008 | +0.0001 | -0.0002 | +0.0005 | 0.6075 | not separated | not separated | True |
| auc | T-full | -0.0406 | -0.0405 | -0.0001 | -0.0004 | +0.0002 | 0.6190 | behind | behind | True |
| auc | D-b025 | +0.0008 | +0.0010 | -0.0001 | -0.0004 | +0.0002 | 0.5324 | not separated | not separated | True |
| auc | U-rbf | -0.0013 | -0.0012 | -0.0002 | -0.0003 | +0.0000 | 0.1692 | not separated | not separated | True |
| auc | U-pool | -0.0406 | -0.0405 | -0.0000 | -0.0002 | +0.0001 | 0.8829 | behind | behind | True |
| auc | U025-rbf | -0.0001 | -0.0000 | -0.0001 | -0.0003 | +0.0000 | 0.3069 | not separated | not separated | True |
| auc | U025-pool | -0.0394 | -0.0394 | +0.0000 | -0.0001 | +0.0002 | 0.7502 | behind | behind | True |
| auc | Tb-rbf | +0.0003 | +0.0004 | -0.0001 | -0.0004 | +0.0003 | 0.7331 | not separated | not separated | True |
| auc | T-pool-6 | -0.0341 | -0.0341 | -0.0000 | -0.0004 | +0.0003 | 0.9517 | behind | behind | True |
| auc | U-pool-6 | -0.0378 | -0.0375 | -0.0002 | -0.0005 | -0.0000 | 0.1539 | behind | behind | True |
