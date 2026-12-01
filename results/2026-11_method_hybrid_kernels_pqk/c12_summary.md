## Pipeline check: recomputed rbf_cv and C7t_* against the stored values

6800 (cell, seed, method) rows in common; largest absolute AUC difference 0.01677, mean 0.000043; rows above 1e-3: 12; by method (largest difference): rbf_cv 0.00929, C7t_avg 0.00076, C7t_cka_select 0.00044, C7t_cv_select 0.01677, C7t_alignf 0.00041

## Contrasts (AUC; Holm within each group; the C3 row "all six labels" is the per-seed mean over labels and q)

| group | subset | a | b | model | n_seeds | mean_delta | lo90 | hi90 | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | q 4-12 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0012 | -0.0026 | +0.0003 | 8 | 0.2181 | 1.0000 |
| B | q 4-12 | HB_avg | C12_avg | rad-dino | 20 | +0.0009 | -0.0005 | +0.0021 | 11 | 0.3072 | 1.0000 |
| B | q 4-12 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0011 | -0.0025 | +0.0003 | 7 | 0.2072 | 1.0000 |
| B | q 4-12 | HB_avg | C7t_avg | rad-dino | 20 | +0.0005 | -0.0008 | +0.0017 | 11 | 0.5611 | 1.0000 |
| B | q 4-12 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0000 | -0.0006 | +0.0007 | 9 | 0.9249 | 1.0000 |
| B | q 4-12 | C12_avg | C7t_avg | rad-dino | 20 | -0.0004 | -0.0012 | +0.0004 | 8 | 0.4274 | 1.0000 |
| B | q 4-12 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0033 | +0.0013 | +0.0053 | 15 | 0.0144 | 0.6485 |
| B | q 4-12 | HB_cka_select | C12_cka_select | rad-dino | 20 | -0.0006 | -0.0021 | +0.0007 | 10 | 0.4603 | 1.0000 |
| B | q 4-12 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0034 | +0.0014 | +0.0054 | 14 | 0.0151 | 0.6662 |
| B | q 4-12 | HB_cka_select | C7t_cka_select | rad-dino | 20 | -0.0004 | -0.0017 | +0.0010 | 10 | 0.6260 | 1.0000 |
| B | q 4-12 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0001 | -0.0011 | +0.0011 | 10 | 0.9399 | 1.0000 |
| B | q 4-12 | C12_cka_select | C7t_cka_select | rad-dino | 20 | +0.0003 | -0.0003 | +0.0008 | 7 | 0.5283 | 1.0000 |
| B | q 4-12 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0027 | +0.0013 | 11 | 0.6221 | 1.0000 |
| B | q 4-12 | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0017 | -0.0033 | -0.0002 | 8 | 0.0885 | 1.0000 |
| B | q 4-12 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0027 | +0.0013 | 11 | 0.6221 | 1.0000 |
| B | q 4-12 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0017 | -0.0033 | -0.0003 | 8 | 0.0885 | 1.0000 |
| B | q 4-12 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| B | q 4-12 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| B | q 4-12 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0008 | -0.0031 | +0.0013 | 10 | 0.5636 | 1.0000 |
| B | q 4-12 | HB_alignf | C12_alignf | rad-dino | 20 | +0.0057 | +0.0025 | +0.0094 | 13 | 0.0119 | 0.5615 |
| B | q 4-12 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0007 | -0.0012 | +0.0026 | 12 | 0.5503 | 1.0000 |
| B | q 4-12 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0034 | +0.0009 | +0.0060 | 13 | 0.0462 | 1.0000 |
| B | q 4-12 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0015 | -0.0004 | +0.0033 | 14 | 0.1943 | 1.0000 |
| B | q 4-12 | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0024 | -0.0058 | +0.0013 | 8 | 0.3013 | 1.0000 |
| B | q 64-256 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0009 | -0.0024 | +0.0005 | 10 | 0.3609 | 1.0000 |
| B | q 64-256 | HB_avg | C12_avg | rad-dino | 20 | +0.0014 | -0.0000 | +0.0027 | 14 | 0.1347 | 1.0000 |
| B | q 64-256 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0003 | -0.0013 | +0.0018 | 11 | 0.7685 | 1.0000 |
| B | q 64-256 | HB_avg | C7t_avg | rad-dino | 20 | +0.0016 | +0.0001 | +0.0032 | 14 | 0.1145 | 1.0000 |
| B | q 64-256 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0012 | +0.0004 | +0.0020 | 15 | 0.0257 | 1.0000 |
| B | q 64-256 | C12_avg | C7t_avg | rad-dino | 20 | +0.0003 | -0.0003 | +0.0008 | 9 | 0.4391 | 1.0000 |
| B | q 64-256 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0033 | +0.0013 | +0.0052 | 14 | 0.0155 | 0.6669 |
| B | q 64-256 | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0031 | +0.0005 | +0.0058 | 14 | 0.0761 | 1.0000 |
| B | q 64-256 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0016 | +0.0001 | +0.0031 | 12 | 0.1023 | 1.0000 |
| B | q 64-256 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0016 | -0.0007 | +0.0040 | 11 | 0.3197 | 1.0000 |
| B | q 64-256 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0017 | -0.0030 | -0.0005 | 4 | 0.0361 | 1.0000 |
| B | q 64-256 | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0016 | -0.0031 | -0.0001 | 8 | 0.1134 | 1.0000 |
| B | q 64-256 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0013 | -0.0031 | +0.0003 | 8 | 0.2265 | 1.0000 |
| B | q 64-256 | HB_cv_select | C12_cv_select | rad-dino | 20 | +0.0021 | -0.0004 | +0.0049 | 11 | 0.2614 | 1.0000 |
| B | q 64-256 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0013 | -0.0030 | +0.0003 | 8 | 0.2265 | 1.0000 |
| B | q 64-256 | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0021 | -0.0004 | +0.0050 | 11 | 0.2614 | 1.0000 |
| B | q 64-256 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| B | q 64-256 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| B | q 64-256 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0033 | +0.0014 | +0.0052 | 13 | 0.0125 | 0.5767 |
| B | q 64-256 | HB_alignf | C12_alignf | rad-dino | 20 | +0.0031 | +0.0005 | +0.0058 | 14 | 0.0745 | 1.0000 |
| B | q 64-256 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0022 | +0.0005 | +0.0038 | 14 | 0.0490 | 1.0000 |
| B | q 64-256 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0018 | -0.0006 | +0.0042 | 12 | 0.2429 | 1.0000 |
| B | q 64-256 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0011 | -0.0020 | -0.0003 | 6 | 0.0405 | 1.0000 |
| B | q 64-256 | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0013 | -0.0021 | -0.0005 | 4 | 0.0114 | 0.5457 |
| C3 | Atelectasis | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0032 | -0.0051 | -0.0015 | 6 | 0.0063 | 0.9338 |
| C3 | Atelectasis | HB_avg | C12_avg | rad-dino | 20 | -0.0015 | -0.0038 | +0.0006 | 7 | 0.2855 | 1.0000 |
| C3 | Atelectasis | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0031 | -0.0050 | -0.0014 | 6 | 0.0086 | 1.0000 |
| C3 | Atelectasis | HB_avg | C7t_avg | rad-dino | 20 | -0.0009 | -0.0026 | +0.0007 | 8 | 0.3787 | 1.0000 |
| C3 | Atelectasis | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0001 | -0.0006 | +0.0008 | 8 | 0.8508 | 1.0000 |
| C3 | Atelectasis | C12_avg | C7t_avg | rad-dino | 20 | +0.0006 | -0.0004 | +0.0016 | 13 | 0.3677 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | -0.0026 | -0.0051 | -0.0004 | 8 | 0.0883 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0029 | -0.0001 | +0.0059 | 11 | 0.1437 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0021 | -0.0049 | +0.0004 | 8 | 0.2092 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0027 | +0.0001 | +0.0055 | 12 | 0.1217 | 1.0000 |
| C3 | Atelectasis | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0005 | +0.0001 | +0.0010 | 6 | 0.1016 | 1.0000 |
| C3 | Atelectasis | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0002 | -0.0024 | +0.0019 | 8 | 0.9111 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0025 | +0.0010 | 11 | 0.6910 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C12_cv_select | rad-dino | 20 | +0.0017 | +0.0003 | +0.0031 | 15 | 0.0628 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0025 | +0.0009 | 11 | 0.6910 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0017 | +0.0003 | +0.0031 | 15 | 0.0628 | 1.0000 |
| C3 | Atelectasis | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Atelectasis | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0015 | -0.0041 | +0.0010 | 9 | 0.3482 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C12_alignf | rad-dino | 20 | +0.0092 | +0.0045 | +0.0141 | 13 | 0.0063 | 0.9338 |
| C3 | Atelectasis | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0016 | -0.0038 | +0.0005 | 7 | 0.2278 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0029 | +0.0003 | +0.0059 | 14 | 0.1205 | 1.0000 |
| C3 | Atelectasis | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0001 | -0.0018 | +0.0015 | 11 | 0.9056 | 1.0000 |
| C3 | Atelectasis | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0064 | -0.0102 | -0.0027 | 7 | 0.0092 | 1.0000 |
| C3 | Cardiomegaly | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0052 | -0.0063 | -0.0040 | 0 | 0.0000 | 0.0003 |
| C3 | Cardiomegaly | HB_avg | C12_avg | rad-dino | 20 | -0.0018 | -0.0041 | +0.0005 | 9 | 0.2220 | 1.0000 |
| C3 | Cardiomegaly | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0048 | -0.0062 | -0.0034 | 1 | 0.0000 | 0.0044 |
| C3 | Cardiomegaly | HB_avg | C7t_avg | rad-dino | 20 | -0.0012 | -0.0032 | +0.0009 | 9 | 0.3618 | 1.0000 |
| C3 | Cardiomegaly | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0004 | -0.0003 | +0.0010 | 12 | 0.3663 | 1.0000 |
| C3 | Cardiomegaly | C12_avg | C7t_avg | rad-dino | 20 | +0.0006 | -0.0007 | +0.0019 | 13 | 0.4484 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | -0.0017 | -0.0034 | -0.0000 | 8 | 0.1124 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0038 | +0.0001 | +0.0073 | 13 | 0.1112 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0017 | -0.0034 | -0.0001 | 8 | 0.1127 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0044 | +0.0007 | +0.0079 | 13 | 0.0715 | 1.0000 |
| C3 | Cardiomegaly | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0000 | -0.0000 | +0.0001 | 2 | 0.7500 | 1.0000 |
| C3 | Cardiomegaly | C12_cka_select | C7t_cka_select | rad-dino | 20 | +0.0006 | -0.0005 | +0.0019 | 5 | 0.4209 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0005 | -0.0016 | +0.0006 | 10 | 0.4807 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0031 | -0.0058 | -0.0006 | 7 | 0.0724 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0005 | -0.0016 | +0.0006 | 10 | 0.4807 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0031 | -0.0058 | -0.0005 | 7 | 0.0724 | 1.0000 |
| C3 | Cardiomegaly | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Cardiomegaly | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0004 | -0.0030 | +0.0023 | 10 | 0.8254 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C12_alignf | rad-dino | 20 | +0.0096 | +0.0040 | +0.0154 | 12 | 0.0154 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0004 | -0.0025 | +0.0021 | 7 | 0.8055 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0040 | +0.0008 | +0.0071 | 14 | 0.0575 | 1.0000 |
| C3 | Cardiomegaly | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0001 | -0.0023 | +0.0023 | 8 | 0.9682 | 1.0000 |
| C3 | Cardiomegaly | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0055 | -0.0101 | -0.0011 | 8 | 0.0632 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0026 | -0.0046 | -0.0006 | 8 | 0.0469 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C12_avg | rad-dino | 20 | -0.0009 | -0.0024 | +0.0006 | 8 | 0.3355 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0027 | -0.0045 | -0.0009 | 7 | 0.0296 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C7t_avg | rad-dino | 20 | -0.0004 | -0.0017 | +0.0010 | 11 | 0.6437 | 1.0000 |
| C3 | Lung Opacity | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0001 | -0.0007 | +0.0005 | 10 | 0.8579 | 1.0000 |
| C3 | Lung Opacity | C12_avg | C7t_avg | rad-dino | 20 | +0.0005 | -0.0006 | +0.0017 | 13 | 0.4880 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0028 | +0.0021 | 8 | 0.7950 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0067 | +0.0020 | +0.0115 | 14 | 0.0343 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0029 | +0.0015 | 8 | 0.5776 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0067 | +0.0024 | +0.0111 | 15 | 0.0211 | 1.0000 |
| C3 | Lung Opacity | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0015 | +0.0004 | 4 | 0.7734 | 1.0000 |
| C3 | Lung Opacity | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0000 | -0.0026 | +0.0021 | 8 | 0.9858 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0020 | +0.0005 | 7 | 0.3493 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0016 | -0.0048 | +0.0015 | 10 | 0.4188 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0020 | +0.0005 | 7 | 0.3493 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0016 | -0.0049 | +0.0015 | 10 | 0.4188 | 1.0000 |
| C3 | Lung Opacity | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Lung Opacity | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0004 | -0.0020 | +0.0031 | 9 | 0.7890 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C12_alignf | rad-dino | 20 | +0.0104 | +0.0050 | +0.0163 | 16 | 0.0091 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0011 | -0.0012 | +0.0033 | 10 | 0.4653 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0063 | +0.0036 | +0.0093 | 15 | 0.0014 | 0.2098 |
| C3 | Lung Opacity | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0006 | -0.0011 | +0.0026 | 11 | 0.6053 | 1.0000 |
| C3 | Lung Opacity | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0041 | -0.0096 | +0.0010 | 9 | 0.2408 | 1.0000 |
| C3 | No Finding | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0026 | -0.0040 | -0.0012 | 5 | 0.0085 | 1.0000 |
| C3 | No Finding | HB_avg | C12_avg | rad-dino | 20 | -0.0017 | -0.0031 | -0.0003 | 6 | 0.0600 | 1.0000 |
| C3 | No Finding | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0033 | -0.0045 | -0.0020 | 4 | 0.0004 | 0.0642 |
| C3 | No Finding | HB_avg | C7t_avg | rad-dino | 20 | -0.0015 | -0.0028 | -0.0002 | 7 | 0.0759 | 1.0000 |
| C3 | No Finding | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0007 | -0.0014 | -0.0000 | 6 | 0.1120 | 1.0000 |
| C3 | No Finding | C12_avg | C7t_avg | rad-dino | 20 | +0.0002 | -0.0004 | +0.0008 | 11 | 0.5901 | 1.0000 |
| C3 | No Finding | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0017 | -0.0001 | +0.0033 | 15 | 0.1468 | 1.0000 |
| C3 | No Finding | HB_cka_select | C12_cka_select | rad-dino | 20 | -0.0003 | -0.0021 | +0.0017 | 10 | 0.8364 | 1.0000 |
| C3 | No Finding | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0005 | -0.0010 | +0.0020 | 12 | 0.5922 | 1.0000 |
| C3 | No Finding | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0004 | -0.0016 | +0.0025 | 11 | 0.7348 | 1.0000 |
| C3 | No Finding | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0012 | -0.0017 | -0.0006 | 4 | 0.0038 | 0.5751 |
| C3 | No Finding | C12_cka_select | C7t_cka_select | rad-dino | 20 | +0.0007 | -0.0001 | +0.0015 | 10 | 0.1583 | 1.0000 |
| C3 | No Finding | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0007 | +0.0005 | 12 | 0.8942 | 1.0000 |
| C3 | No Finding | HB_cv_select | C12_cv_select | rad-dino | 20 | +0.0025 | +0.0005 | +0.0044 | 14 | 0.0556 | 1.0000 |
| C3 | No Finding | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0007 | +0.0005 | 12 | 0.8942 | 1.0000 |
| C3 | No Finding | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0025 | +0.0006 | +0.0045 | 14 | 0.0556 | 1.0000 |
| C3 | No Finding | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | No Finding | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | No Finding | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0006 | -0.0025 | +0.0012 | 8 | 0.6010 | 1.0000 |
| C3 | No Finding | HB_alignf | C12_alignf | rad-dino | 20 | +0.0007 | -0.0014 | +0.0028 | 9 | 0.6235 | 1.0000 |
| C3 | No Finding | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0002 | -0.0020 | +0.0016 | 11 | 0.8720 | 1.0000 |
| C3 | No Finding | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0005 | -0.0018 | +0.0028 | 10 | 0.7581 | 1.0000 |
| C3 | No Finding | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0004 | -0.0002 | +0.0011 | 11 | 0.2597 | 1.0000 |
| C3 | No Finding | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0002 | -0.0011 | +0.0007 | 8 | 0.7035 | 1.0000 |
| C3 | Pleural Effusion | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0066 | -0.0085 | -0.0048 | 2 | 0.0000 | 0.0049 |
| C3 | Pleural Effusion | HB_avg | C12_avg | rad-dino | 20 | -0.0020 | -0.0037 | -0.0002 | 6 | 0.0825 | 1.0000 |
| C3 | Pleural Effusion | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0061 | -0.0080 | -0.0043 | 3 | 0.0000 | 0.0067 |
| C3 | Pleural Effusion | HB_avg | C7t_avg | rad-dino | 20 | -0.0016 | -0.0028 | -0.0003 | 7 | 0.0619 | 1.0000 |
| C3 | Pleural Effusion | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0005 | +0.0001 | +0.0011 | 12 | 0.1089 | 1.0000 |
| C3 | Pleural Effusion | C12_avg | C7t_avg | rad-dino | 20 | +0.0004 | -0.0004 | +0.0013 | 11 | 0.4316 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0017 | +0.0005 | 8 | 0.4148 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0034 | +0.0018 | +0.0052 | 13 | 0.0058 | 0.8654 |
| C3 | Pleural Effusion | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0017 | +0.0005 | 8 | 0.3899 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0022 | +0.0003 | +0.0042 | 14 | 0.0756 | 1.0000 |
| C3 | Pleural Effusion | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0000 | -0.0001 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Pleural Effusion | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0012 | -0.0032 | +0.0008 | 4 | 0.3665 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | +0.0005 | -0.0002 | +0.0013 | 11 | 0.2846 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0017 | -0.0031 | -0.0003 | 5 | 0.0756 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0005 | -0.0002 | +0.0013 | 11 | 0.2846 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0017 | -0.0031 | -0.0003 | 5 | 0.0756 | 1.0000 |
| C3 | Pleural Effusion | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Pleural Effusion | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0010 | -0.0022 | +0.0002 | 10 | 0.1841 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C12_alignf | rad-dino | 20 | +0.0030 | +0.0000 | +0.0061 | 12 | 0.1300 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0005 | -0.0016 | +0.0006 | 8 | 0.4459 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0019 | +0.0008 | +0.0030 | 17 | 0.0130 | 1.0000 |
| C3 | Pleural Effusion | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0005 | -0.0001 | +0.0010 | 15 | 0.1676 | 1.0000 |
| C3 | Pleural Effusion | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0011 | -0.0037 | +0.0015 | 9 | 0.5098 | 1.0000 |
| C3 | Support Devices | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0047 | -0.0059 | -0.0036 | 2 | 0.0000 | 0.0019 |
| C3 | Support Devices | HB_avg | C12_avg | rad-dino | 20 | +0.0004 | -0.0008 | +0.0016 | 11 | 0.5921 | 1.0000 |
| C3 | Support Devices | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0047 | -0.0060 | -0.0033 | 2 | 0.0000 | 0.0052 |
| C3 | Support Devices | HB_avg | C7t_avg | rad-dino | 20 | -0.0004 | -0.0016 | +0.0007 | 10 | 0.5876 | 1.0000 |
| C3 | Support Devices | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0001 | -0.0003 | +0.0004 | 11 | 0.7857 | 1.0000 |
| C3 | Support Devices | C12_avg | C7t_avg | rad-dino | 20 | -0.0008 | -0.0015 | -0.0001 | 7 | 0.0883 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0003 | -0.0003 | +0.0010 | 11 | 0.4261 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0054 | +0.0033 | +0.0074 | 16 | 0.0008 | 0.1286 |
| C3 | Support Devices | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0001 | -0.0006 | +0.0008 | 9 | 0.7782 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0034 | +0.0013 | +0.0055 | 14 | 0.0161 | 1.0000 |
| C3 | Support Devices | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0005 | +0.0001 | 5 | 0.3203 | 1.0000 |
| C3 | Support Devices | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0020 | -0.0039 | +0.0000 | 5 | 0.1181 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0007 | +0.0002 | 9 | 0.4269 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C12_cv_select | rad-dino | 20 | +0.0032 | +0.0010 | +0.0054 | 15 | 0.0275 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0007 | +0.0002 | 9 | 0.4269 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0032 | +0.0012 | +0.0054 | 15 | 0.0275 | 1.0000 |
| C3 | Support Devices | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Support Devices | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | Support Devices | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0003 | -0.0003 | +0.0009 | 9 | 0.4803 | 1.0000 |
| C3 | Support Devices | HB_alignf | C12_alignf | rad-dino | 20 | +0.0045 | +0.0028 | +0.0062 | 14 | 0.0005 | 0.0746 |
| C3 | Support Devices | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0002 | -0.0005 | +0.0008 | 9 | 0.6947 | 1.0000 |
| C3 | Support Devices | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0040 | +0.0026 | +0.0053 | 17 | 0.0002 | 0.0246 |
| C3 | Support Devices | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0001 | -0.0004 | +0.0001 | 10 | 0.4548 | 1.0000 |
| C3 | Support Devices | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0005 | -0.0018 | +0.0006 | 11 | 0.4683 | 1.0000 |
| C3 | all six labels | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0042 | -0.0048 | -0.0036 | 0 | 0.0000 | 0.0003 |
| C3 | all six labels | HB_avg | C12_avg | rad-dino | 20 | -0.0013 | -0.0021 | -0.0004 | 6 | 0.0277 | 1.0000 |
| C3 | all six labels | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0041 | -0.0049 | -0.0034 | 0 | 0.0000 | 0.0003 |
| C3 | all six labels | HB_avg | C7t_avg | rad-dino | 20 | -0.0010 | -0.0016 | -0.0003 | 4 | 0.0239 | 1.0000 |
| C3 | all six labels | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0001 | -0.0002 | +0.0003 | 10 | 0.7738 | 1.0000 |
| C3 | all six labels | C12_avg | C7t_avg | rad-dino | 20 | +0.0003 | -0.0001 | +0.0006 | 14 | 0.2533 | 1.0000 |
| C3 | all six labels | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0012 | +0.0001 | 7 | 0.1805 | 1.0000 |
| C3 | all six labels | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0037 | +0.0023 | +0.0051 | 15 | 0.0007 | 0.1068 |
| C3 | all six labels | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0014 | -0.0002 | 6 | 0.0557 | 1.0000 |
| C3 | all six labels | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0033 | +0.0018 | +0.0047 | 16 | 0.0025 | 0.3738 |
| C3 | all six labels | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0004 | +0.0000 | 6 | 0.1429 | 1.0000 |
| C3 | all six labels | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0003 | -0.0010 | +0.0004 | 9 | 0.4283 | 1.0000 |
| C3 | all six labels | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0003 | -0.0008 | +0.0002 | 11 | 0.4035 | 1.0000 |
| C3 | all six labels | HB_cv_select | C12_cv_select | rad-dino | 20 | +0.0002 | -0.0007 | +0.0010 | 11 | 0.7618 | 1.0000 |
| C3 | all six labels | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0003 | -0.0008 | +0.0002 | 11 | 0.4035 | 1.0000 |
| C3 | all six labels | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0002 | -0.0007 | +0.0010 | 11 | 0.7618 | 1.0000 |
| C3 | all six labels | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | all six labels | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C3 | all six labels | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0005 | -0.0011 | +0.0002 | 9 | 0.2695 | 1.0000 |
| C3 | all six labels | HB_alignf | C12_alignf | rad-dino | 20 | +0.0062 | +0.0046 | +0.0080 | 18 | 0.0000 | 0.0019 |
| C3 | all six labels | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0003 | -0.0011 | +0.0006 | 11 | 0.6362 | 1.0000 |
| C3 | all six labels | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0033 | +0.0019 | +0.0045 | 16 | 0.0009 | 0.1442 |
| C3 | all six labels | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0002 | -0.0005 | +0.0009 | 11 | 0.6546 | 1.0000 |
| C3 | all six labels | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0030 | -0.0044 | -0.0016 | 6 | 0.0021 | 0.3206 |
| C2 | 100 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0092 | -0.0145 | -0.0043 | 6 | 0.0059 | 0.6221 |
| C2 | 100 | HB_avg | C12_avg | rad-dino | 20 | -0.0097 | -0.0146 | -0.0052 | 5 | 0.0011 | 0.1314 |
| C2 | 100 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0077 | -0.0128 | -0.0030 | 7 | 0.0173 | 1.0000 |
| C2 | 100 | HB_avg | C7t_avg | rad-dino | 20 | -0.0087 | -0.0128 | -0.0046 | 3 | 0.0027 | 0.3009 |
| C2 | 100 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0015 | +0.0004 | +0.0026 | 13 | 0.0443 | 1.0000 |
| C2 | 100 | C12_avg | C7t_avg | rad-dino | 20 | +0.0010 | -0.0004 | +0.0026 | 11 | 0.2834 | 1.0000 |
| C2 | 100 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0028 | -0.0061 | +0.0129 | 10 | 0.6735 | 1.0000 |
| C2 | 100 | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0232 | +0.0056 | +0.0416 | 14 | 0.0504 | 1.0000 |
| C2 | 100 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0059 | -0.0122 | +0.0007 | 8 | 0.1651 | 1.0000 |
| C2 | 100 | HB_cka_select | C7t_cka_select | rad-dino | 20 | -0.0048 | -0.0151 | +0.0052 | 9 | 0.4482 | 1.0000 |
| C2 | 100 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0087 | -0.0173 | -0.0014 | 0 | 0.2500 | 1.0000 |
| C2 | 100 | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0280 | -0.0399 | -0.0166 | 0 | 0.0005 | 0.0586 |
| C2 | 100 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0086 | +0.0077 | 8 | 0.9417 | 1.0000 |
| C2 | 100 | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0008 | -0.0093 | +0.0086 | 6 | 0.8905 | 1.0000 |
| C2 | 100 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0084 | +0.0081 | 8 | 0.9417 | 1.0000 |
| C2 | 100 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0008 | -0.0095 | +0.0085 | 6 | 0.8905 | 1.0000 |
| C2 | 100 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 100 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 100 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0011 | -0.0068 | +0.0108 | 10 | 0.8809 | 1.0000 |
| C2 | 100 | HB_alignf | C12_alignf | rad-dino | 20 | -0.0056 | -0.0159 | +0.0042 | 8 | 0.4070 | 1.0000 |
| C2 | 100 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0046 | -0.0097 | +0.0004 | 6 | 0.1606 | 1.0000 |
| C2 | 100 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0003 | -0.0078 | +0.0086 | 12 | 0.9528 | 1.0000 |
| C2 | 100 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0057 | -0.0137 | +0.0003 | 8 | 0.2000 | 1.0000 |
| C2 | 100 | C12_alignf | C7t_alignf | rad-dino | 20 | +0.0059 | +0.0003 | +0.0120 | 12 | 0.1151 | 1.0000 |
| C2 | 200 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0081 | -0.0127 | -0.0036 | 6 | 0.0089 | 0.8934 |
| C2 | 200 | HB_avg | C12_avg | rad-dino | 20 | -0.0120 | -0.0208 | -0.0053 | 4 | 0.0006 | 0.0752 |
| C2 | 200 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0061 | -0.0104 | -0.0020 | 7 | 0.0261 | 1.0000 |
| C2 | 200 | HB_avg | C7t_avg | rad-dino | 20 | -0.0105 | -0.0173 | -0.0054 | 5 | 0.0006 | 0.0742 |
| C2 | 200 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0020 | +0.0007 | +0.0034 | 14 | 0.0198 | 1.0000 |
| C2 | 200 | C12_avg | C7t_avg | rad-dino | 20 | +0.0015 | -0.0002 | +0.0035 | 11 | 0.2421 | 1.0000 |
| C2 | 200 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0004 | -0.0079 | +0.0096 | 9 | 0.9462 | 1.0000 |
| C2 | 200 | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0268 | +0.0132 | +0.0411 | 13 | 0.0061 | 0.6387 |
| C2 | 200 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0105 | -0.0184 | -0.0031 | 7 | 0.0425 | 1.0000 |
| C2 | 200 | HB_cka_select | C7t_cka_select | rad-dino | 20 | -0.0014 | -0.0110 | +0.0076 | 10 | 0.8074 | 1.0000 |
| C2 | 200 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0110 | -0.0204 | -0.0028 | 6 | 0.0781 | 1.0000 |
| C2 | 200 | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0282 | -0.0404 | -0.0161 | 1 | 0.0015 | 0.1685 |
| C2 | 200 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0056 | -0.0119 | +0.0007 | 5 | 0.1722 | 1.0000 |
| C2 | 200 | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0070 | -0.0161 | +0.0027 | 7 | 0.2544 | 1.0000 |
| C2 | 200 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0056 | -0.0118 | +0.0005 | 5 | 0.1722 | 1.0000 |
| C2 | 200 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0070 | -0.0160 | +0.0025 | 7 | 0.2544 | 1.0000 |
| C2 | 200 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 200 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 200 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | -0.0046 | -0.0100 | +0.0007 | 7 | 0.1868 | 1.0000 |
| C2 | 200 | HB_alignf | C12_alignf | rad-dino | 20 | -0.0040 | -0.0132 | +0.0051 | 8 | 0.4942 | 1.0000 |
| C2 | 200 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0061 | -0.0109 | -0.0015 | 7 | 0.0533 | 1.0000 |
| C2 | 200 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0003 | -0.0074 | +0.0084 | 10 | 0.9544 | 1.0000 |
| C2 | 200 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0015 | -0.0070 | +0.0041 | 10 | 0.6842 | 1.0000 |
| C2 | 200 | C12_alignf | C7t_alignf | rad-dino | 20 | +0.0043 | -0.0022 | +0.0114 | 10 | 0.3298 | 1.0000 |
| C2 | 283 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0074 | -0.0107 | -0.0040 | 4 | 0.0023 | 0.2600 |
| C2 | 283 | HB_avg | C12_avg | rad-dino | 20 | -0.0057 | -0.0098 | -0.0022 | 6 | 0.0077 | 0.7821 |
| C2 | 283 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0069 | -0.0100 | -0.0037 | 3 | 0.0030 | 0.3249 |
| C2 | 283 | HB_avg | C7t_avg | rad-dino | 20 | -0.0061 | -0.0103 | -0.0026 | 4 | 0.0065 | 0.6691 |
| C2 | 283 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0005 | -0.0004 | +0.0015 | 10 | 0.4109 | 1.0000 |
| C2 | 283 | C12_avg | C7t_avg | rad-dino | 20 | -0.0004 | -0.0015 | +0.0007 | 8 | 0.5439 | 1.0000 |
| C2 | 283 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0029 | -0.0036 | +0.0100 | 10 | 0.5064 | 1.0000 |
| C2 | 283 | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0288 | +0.0147 | +0.0438 | 14 | 0.0017 | 0.1972 |
| C2 | 283 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0074 | -0.0133 | -0.0016 | 6 | 0.0518 | 1.0000 |
| C2 | 283 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0054 | -0.0033 | +0.0144 | 11 | 0.3355 | 1.0000 |
| C2 | 283 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0103 | -0.0199 | -0.0027 | 1 | 0.0469 | 1.0000 |
| C2 | 283 | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0234 | -0.0352 | -0.0128 | 0 | 0.0020 | 0.2207 |
| C2 | 283 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0055 | -0.0112 | -0.0002 | 7 | 0.1199 | 1.0000 |
| C2 | 283 | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0083 | -0.0186 | +0.0009 | 7 | 0.1982 | 1.0000 |
| C2 | 283 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0055 | -0.0112 | -0.0003 | 7 | 0.1199 | 1.0000 |
| C2 | 283 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0083 | -0.0183 | +0.0011 | 7 | 0.1982 | 1.0000 |
| C2 | 283 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 283 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 283 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0014 | -0.0040 | +0.0071 | 11 | 0.7016 | 1.0000 |
| C2 | 283 | HB_alignf | C12_alignf | rad-dino | 20 | +0.0062 | -0.0010 | +0.0136 | 14 | 0.1865 | 1.0000 |
| C2 | 283 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0012 | -0.0040 | +0.0067 | 10 | 0.7142 | 1.0000 |
| C2 | 283 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0057 | -0.0003 | +0.0121 | 11 | 0.1623 | 1.0000 |
| C2 | 283 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0001 | -0.0040 | +0.0035 | 12 | 0.9527 | 1.0000 |
| C2 | 283 | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0005 | -0.0054 | +0.0042 | 9 | 0.8673 | 1.0000 |
| C2 | 400 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0054 | -0.0079 | -0.0028 | 4 | 0.0037 | 0.4002 |
| C2 | 400 | HB_avg | C12_avg | rad-dino | 20 | -0.0038 | -0.0060 | -0.0015 | 6 | 0.0178 | 1.0000 |
| C2 | 400 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0056 | -0.0082 | -0.0028 | 4 | 0.0056 | 0.5941 |
| C2 | 400 | HB_avg | C7t_avg | rad-dino | 20 | -0.0042 | -0.0064 | -0.0021 | 4 | 0.0060 | 0.6311 |
| C2 | 400 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0002 | -0.0009 | +0.0004 | 10 | 0.6502 | 1.0000 |
| C2 | 400 | C12_avg | C7t_avg | rad-dino | 20 | -0.0005 | -0.0016 | +0.0006 | 6 | 0.5006 | 1.0000 |
| C2 | 400 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0078 | +0.0035 | +0.0121 | 16 | 0.0082 | 0.8251 |
| C2 | 400 | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0266 | +0.0141 | +0.0404 | 15 | 0.0014 | 0.1580 |
| C2 | 400 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0036 | -0.0025 | +0.0094 | 13 | 0.3466 | 1.0000 |
| C2 | 400 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0059 | +0.0004 | +0.0120 | 12 | 0.1399 | 1.0000 |
| C2 | 400 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0042 | -0.0095 | +0.0003 | 2 | 0.2656 | 1.0000 |
| C2 | 400 | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0207 | -0.0326 | -0.0103 | 0 | 0.0020 | 0.2207 |
| C2 | 400 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0039 | -0.0096 | +0.0026 | 7 | 0.3347 | 1.0000 |
| C2 | 400 | HB_cv_select | C12_cv_select | rad-dino | 20 | -0.0025 | -0.0062 | +0.0010 | 9 | 0.2885 | 1.0000 |
| C2 | 400 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0039 | -0.0096 | +0.0024 | 7 | 0.3347 | 1.0000 |
| C2 | 400 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0025 | -0.0063 | +0.0011 | 9 | 0.2885 | 1.0000 |
| C2 | 400 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 400 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 400 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0029 | -0.0010 | +0.0071 | 11 | 0.2670 | 1.0000 |
| C2 | 400 | HB_alignf | C12_alignf | rad-dino | 20 | +0.0111 | +0.0039 | +0.0188 | 13 | 0.0248 | 1.0000 |
| C2 | 400 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0042 | +0.0008 | +0.0081 | 14 | 0.0686 | 1.0000 |
| C2 | 400 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0070 | +0.0018 | +0.0127 | 13 | 0.0449 | 1.0000 |
| C2 | 400 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0013 | -0.0017 | +0.0042 | 12 | 0.5006 | 1.0000 |
| C2 | 400 | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0040 | -0.0094 | +0.0008 | 8 | 0.2346 | 1.0000 |
| C2 | 600 | HB_avg | C12_avg | medsiglip-448-v2 | 20 | -0.0042 | -0.0068 | -0.0017 | 5 | 0.0144 | 1.0000 |
| C2 | 600 | HB_avg | C12_avg | rad-dino | 20 | -0.0008 | -0.0028 | +0.0012 | 9 | 0.5115 | 1.0000 |
| C2 | 600 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0042 | -0.0070 | -0.0016 | 4 | 0.0168 | 1.0000 |
| C2 | 600 | HB_avg | C7t_avg | rad-dino | 20 | -0.0019 | -0.0039 | +0.0002 | 8 | 0.1522 | 1.0000 |
| C2 | 600 | C12_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0000 | -0.0007 | +0.0007 | 10 | 0.9540 | 1.0000 |
| C2 | 600 | C12_avg | C7t_avg | rad-dino | 20 | -0.0010 | -0.0021 | +0.0001 | 8 | 0.1519 | 1.0000 |
| C2 | 600 | HB_cka_select | C12_cka_select | medsiglip-448-v2 | 20 | +0.0045 | +0.0003 | +0.0085 | 12 | 0.0918 | 1.0000 |
| C2 | 600 | HB_cka_select | C12_cka_select | rad-dino | 20 | +0.0130 | +0.0018 | +0.0263 | 11 | 0.0786 | 1.0000 |
| C2 | 600 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0046 | +0.0006 | +0.0085 | 11 | 0.0763 | 1.0000 |
| C2 | 600 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0063 | +0.0015 | +0.0112 | 12 | 0.0527 | 1.0000 |
| C2 | 600 | C12_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0001 | -0.0005 | +0.0007 | 2 | 0.9375 | 1.0000 |
| C2 | 600 | C12_cka_select | C7t_cka_select | rad-dino | 20 | -0.0067 | -0.0167 | +0.0009 | 6 | 0.4126 | 1.0000 |
| C2 | 600 | HB_cv_select | C12_cv_select | medsiglip-448-v2 | 20 | -0.0044 | -0.0093 | +0.0001 | 7 | 0.1574 | 1.0000 |
| C2 | 600 | HB_cv_select | C12_cv_select | rad-dino | 20 | +0.0001 | -0.0017 | +0.0020 | 10 | 0.9094 | 1.0000 |
| C2 | 600 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0044 | -0.0093 | +0.0003 | 7 | 0.1574 | 1.0000 |
| C2 | 600 | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0001 | -0.0017 | +0.0020 | 10 | 0.9094 | 1.0000 |
| C2 | 600 | C12_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 600 | C12_cv_select | C7t_cv_select | rad-dino | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| C2 | 600 | HB_alignf | C12_alignf | medsiglip-448-v2 | 20 | +0.0017 | -0.0023 | +0.0058 | 12 | 0.5250 | 1.0000 |
| C2 | 600 | HB_alignf | C12_alignf | rad-dino | 20 | +0.0121 | +0.0048 | +0.0207 | 14 | 0.0124 | 1.0000 |
| C2 | 600 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0032 | -0.0003 | +0.0067 | 11 | 0.1715 | 1.0000 |
| C2 | 600 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0071 | +0.0024 | +0.0123 | 13 | 0.0301 | 1.0000 |
| C2 | 600 | C12_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0015 | -0.0018 | +0.0048 | 9 | 0.4975 | 1.0000 |
| C2 | 600 | C12_alignf | C7t_alignf | rad-dino | 20 | -0.0050 | -0.0106 | +0.0000 | 8 | 0.1567 | 1.0000 |

## Decision rule of RUNBOOK.md row H1, applied mechanically

HB_alignf minus C12_alignf on the main label (q 4-12 and q 64-256, MedSigLIP and RAD-DINO): [-0.0008, 0.0057, 0.0033, 0.0031]; C3 RAD-DINO mean over the six labels: +0.0062 (per label: [0.0092, 0.0096, 0.0104, 0.0007, 0.003, 0.0045]). Verdict: **unresolved (between the two pre-specified outcomes)**.
