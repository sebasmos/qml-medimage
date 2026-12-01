## Pipeline check: recomputed rbf_cv and C7t_* against the stored values

6800 (cell, seed, method) rows in common; largest absolute AUC difference 0.00829, mean 0.000038; rows above 1e-3: 5; by method (largest difference): rbf_cv 0.00719, C7t_avg 0.00054, C7t_cka_select 0.00051, C7t_cv_select 0.00829, C7t_alignf 0.00041

## Contrasts (AUC; Holm within each group; the C3 row "all six labels" is the per-seed mean over labels and q)

| group | subset | a | b | model | n_seeds | mean_delta | lo90 | hi90 | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | q 4-12 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | +0.0004 | -0.0005 | +0.0014 | 10 | 0.5043 | 1.0000 |
| B | q 4-12 | HB_avg | C7m_avg | rad-dino | 20 | +0.0007 | -0.0005 | +0.0019 | 10 | 0.3862 | 1.0000 |
| B | q 4-12 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0011 | -0.0025 | +0.0003 | 7 | 0.2088 | 1.0000 |
| B | q 4-12 | HB_avg | C7t_avg | rad-dino | 20 | +0.0005 | -0.0008 | +0.0017 | 11 | 0.5513 | 1.0000 |
| B | q 4-12 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0015 | -0.0025 | -0.0005 | 5 | 0.0250 | 1.0000 |
| B | q 4-12 | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0002 | -0.0010 | +0.0006 | 10 | 0.6954 | 1.0000 |
| B | q 4-12 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0045 | -0.0062 | -0.0028 | 4 | 0.0006 | 0.0482 |
| B | q 4-12 | H7_avg | C7_avg | rad-dino | 20 | -0.0005 | -0.0020 | +0.0008 | 9 | 0.5695 | 1.0000 |
| B | q 4-12 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | +0.0044 | +0.0016 | +0.0072 | 14 | 0.0228 | 1.0000 |
| B | q 4-12 | HB_cka_select | C7m_cka_select | rad-dino | 20 | -0.0008 | -0.0020 | +0.0004 | 9 | 0.2996 | 1.0000 |
| B | q 4-12 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0034 | +0.0013 | +0.0054 | 13 | 0.0148 | 1.0000 |
| B | q 4-12 | HB_cka_select | C7t_cka_select | rad-dino | 20 | -0.0004 | -0.0017 | +0.0009 | 11 | 0.6342 | 1.0000 |
| B | q 4-12 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0010 | -0.0031 | +0.0007 | 9 | 0.4519 | 1.0000 |
| B | q 4-12 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0004 | -0.0003 | +0.0010 | 8 | 0.3457 | 1.0000 |
| B | q 4-12 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0003 | -0.0021 | +0.0014 | 9 | 0.7654 | 1.0000 |
| B | q 4-12 | H7_cka_select | C7_cka_select | rad-dino | 20 | -0.0014 | -0.0032 | +0.0004 | 9 | 0.2513 | 1.0000 |
| B | q 4-12 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | +0.0014 | -0.0010 | +0.0039 | 12 | 0.3854 | 1.0000 |
| B | q 4-12 | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0009 | -0.0021 | +0.0002 | 8 | 0.2561 | 1.0000 |
| B | q 4-12 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0027 | +0.0013 | 11 | 0.6197 | 1.0000 |
| B | q 4-12 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0017 | -0.0033 | -0.0002 | 8 | 0.0906 | 1.0000 |
| B | q 4-12 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0020 | -0.0039 | -0.0003 | 7 | 0.0830 | 1.0000 |
| B | q 4-12 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0009 | -0.0020 | +0.0001 | 8 | 0.2222 | 1.0000 |
| B | q 4-12 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0031 | +0.0024 | 8 | 0.7958 | 1.0000 |
| B | q 4-12 | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0011 | -0.0026 | +0.0004 | 7 | 0.2517 | 1.0000 |
| B | q 4-12 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0004 | -0.0019 | +0.0013 | 8 | 0.6854 | 1.0000 |
| B | q 4-12 | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0004 | -0.0009 | +0.0018 | 10 | 0.5995 | 1.0000 |
| B | q 4-12 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0007 | -0.0012 | +0.0026 | 12 | 0.5496 | 1.0000 |
| B | q 4-12 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0034 | +0.0009 | +0.0060 | 13 | 0.0462 | 1.0000 |
| B | q 4-12 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0011 | -0.0002 | +0.0025 | 12 | 0.1994 | 1.0000 |
| B | q 4-12 | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0029 | +0.0005 | +0.0057 | 13 | 0.0761 | 1.0000 |
| B | q 4-12 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0002 | -0.0022 | +0.0019 | 8 | 0.9056 | 1.0000 |
| B | q 4-12 | H7_alignf | C7_alignf | rad-dino | 20 | +0.0020 | -0.0005 | +0.0047 | 11 | 0.2223 | 1.0000 |
| B | q 4-12 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0091 | -0.0138 | -0.0046 | 5 | 0.0051 | 0.3904 |
| B | q 4-12 | HB_alignf | rbf_cv | rad-dino | 20 | -0.0013 | -0.0030 | +0.0005 | 7 | 0.2572 | 1.0000 |
| B | q 4-12 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0088 | -0.0131 | -0.0044 | 4 | 0.0045 | 0.3431 |
| B | q 4-12 | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0017 | -0.0035 | +0.0002 | 6 | 0.1553 | 1.0000 |
| B | q 64-256 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | +0.0007 | -0.0008 | +0.0022 | 10 | 0.5203 | 1.0000 |
| B | q 64-256 | HB_avg | C7m_avg | rad-dino | 20 | +0.0015 | -0.0006 | +0.0035 | 13 | 0.2863 | 1.0000 |
| B | q 64-256 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | +0.0003 | -0.0014 | +0.0018 | 11 | 0.7850 | 1.0000 |
| B | q 64-256 | HB_avg | C7t_avg | rad-dino | 20 | +0.0016 | +0.0001 | +0.0032 | 14 | 0.1149 | 1.0000 |
| B | q 64-256 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0004 | -0.0019 | +0.0010 | 12 | 0.6774 | 1.0000 |
| B | q 64-256 | C7m_avg | C7tre_avg | rad-dino | 20 | +0.0002 | -0.0008 | +0.0012 | 9 | 0.7853 | 1.0000 |
| B | q 64-256 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0009 | -0.0033 | +0.0015 | 10 | 0.5888 | 1.0000 |
| B | q 64-256 | H7_avg | C7_avg | rad-dino | 20 | +0.0024 | +0.0005 | +0.0042 | 14 | 0.0565 | 1.0000 |
| B | q 64-256 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | +0.0016 | +0.0001 | +0.0032 | 12 | 0.1020 | 1.0000 |
| B | q 64-256 | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0019 | -0.0008 | +0.0050 | 11 | 0.3642 | 1.0000 |
| B | q 64-256 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0017 | +0.0002 | +0.0032 | 12 | 0.1005 | 1.0000 |
| B | q 64-256 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0016 | -0.0007 | +0.0040 | 11 | 0.3173 | 1.0000 |
| B | q 64-256 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | +0.0000 | +0.0000 | +0.0000 | 0 | 1.0000 | 1.0000 |
| B | q 64-256 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | -0.0003 | -0.0011 | +0.0006 | 2 | 0.7500 | 1.0000 |
| B | q 64-256 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | +0.0019 | -0.0004 | +0.0044 | 11 | 0.1984 | 1.0000 |
| B | q 64-256 | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0017 | -0.0009 | +0.0048 | 9 | 0.3762 | 1.0000 |
| B | q 64-256 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | +0.0002 | -0.0010 | +0.0014 | 11 | 0.7906 | 1.0000 |
| B | q 64-256 | HB_cv_select | C7m_cv_select | rad-dino | 20 | +0.0026 | -0.0004 | +0.0062 | 12 | 0.2350 | 1.0000 |
| B | q 64-256 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0012 | -0.0029 | +0.0004 | 8 | 0.2761 | 1.0000 |
| B | q 64-256 | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0021 | -0.0004 | +0.0051 | 11 | 0.2576 | 1.0000 |
| B | q 64-256 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0014 | -0.0028 | -0.0002 | 5 | 0.1256 | 1.0000 |
| B | q 64-256 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0005 | -0.0014 | +0.0002 | 5 | 0.3928 | 1.0000 |
| B | q 64-256 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0012 | -0.0031 | +0.0005 | 10 | 0.3016 | 1.0000 |
| B | q 64-256 | H7_cv_select | C7_cv_select | rad-dino | 20 | +0.0022 | +0.0002 | +0.0045 | 12 | 0.1106 | 1.0000 |
| B | q 64-256 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | +0.0022 | +0.0005 | +0.0038 | 14 | 0.0492 | 1.0000 |
| B | q 64-256 | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0018 | -0.0005 | +0.0042 | 12 | 0.2327 | 1.0000 |
| B | q 64-256 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0022 | +0.0005 | +0.0038 | 14 | 0.0493 | 1.0000 |
| B | q 64-256 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0018 | -0.0006 | +0.0043 | 12 | 0.2445 | 1.0000 |
| B | q 64-256 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0000 | -0.0000 | +0.0000 | 4 | 0.4062 | 1.0000 |
| B | q 64-256 | C7m_alignf | C7tre_alignf | rad-dino | 20 | -0.0000 | -0.0001 | +0.0000 | 4 | 0.3594 | 1.0000 |
| B | q 64-256 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | +0.0024 | +0.0002 | +0.0047 | 12 | 0.0995 | 1.0000 |
| B | q 64-256 | H7_alignf | C7_alignf | rad-dino | 20 | +0.0015 | -0.0006 | +0.0037 | 12 | 0.2703 | 1.0000 |
| B | q 64-256 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0025 | +0.0002 | +0.0048 | 10 | 0.1038 | 1.0000 |
| B | q 64-256 | HB_alignf | rbf_cv | rad-dino | 20 | +0.0026 | +0.0003 | +0.0050 | 13 | 0.0964 | 1.0000 |
| B | q 64-256 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0003 | -0.0018 | +0.0027 | 9 | 0.8372 | 1.0000 |
| B | q 64-256 | C7m_alignf | rbf_cv | rad-dino | 20 | +0.0008 | -0.0006 | +0.0021 | 13 | 0.3679 | 1.0000 |
| B | pooled rules and regimes | HB_pool | C7t_pool | medsiglip-448-v2 | 20 | +0.0020 | +0.0009 | +0.0030 | 16 | 0.0096 | 0.7236 |
| B | pooled rules and regimes | HB_pool | C7m_pool | medsiglip-448-v2 | 20 | +0.0019 | +0.0007 | +0.0032 | 15 | 0.0206 | 1.0000 |
| B | pooled rules and regimes | C7m_pool | C7t_pool | medsiglip-448-v2 | 20 | +0.0000 | -0.0005 | +0.0005 | 8 | 0.9272 | 1.0000 |
| B | pooled rules and regimes | HB_pool | C7t_pool | rad-dino | 20 | +0.0016 | +0.0000 | +0.0032 | 14 | 0.1249 | 1.0000 |
| B | pooled rules and regimes | HB_pool | C7m_pool | rad-dino | 20 | +0.0008 | -0.0007 | +0.0025 | 12 | 0.4351 | 1.0000 |
| B | pooled rules and regimes | C7m_pool | C7t_pool | rad-dino | 20 | +0.0007 | +0.0000 | +0.0015 | 11 | 0.1110 | 1.0000 |
| C3 | Atelectasis | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0007 | -0.0024 | +0.0009 | 10 | 0.5183 | 1.0000 |
| C3 | Atelectasis | HB_avg | C7m_avg | rad-dino | 20 | -0.0001 | -0.0021 | +0.0018 | 11 | 0.9260 | 1.0000 |
| C3 | Atelectasis | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0031 | -0.0050 | -0.0013 | 6 | 0.0088 | 1.0000 |
| C3 | Atelectasis | HB_avg | C7t_avg | rad-dino | 20 | -0.0010 | -0.0026 | +0.0007 | 8 | 0.3568 | 1.0000 |
| C3 | Atelectasis | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0025 | -0.0034 | -0.0015 | 3 | 0.0008 | 0.1771 |
| C3 | Atelectasis | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0008 | -0.0016 | -0.0000 | 6 | 0.1120 | 1.0000 |
| C3 | Atelectasis | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0057 | -0.0077 | -0.0037 | 4 | 0.0002 | 0.0504 |
| C3 | Atelectasis | H7_avg | C7_avg | rad-dino | 20 | -0.0019 | -0.0041 | +0.0003 | 8 | 0.1875 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0028 | -0.0053 | -0.0005 | 8 | 0.0730 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0008 | -0.0018 | +0.0035 | 9 | 0.6097 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0022 | -0.0048 | +0.0004 | 8 | 0.2060 | 1.0000 |
| C3 | Atelectasis | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0027 | +0.0001 | +0.0055 | 11 | 0.1205 | 1.0000 |
| C3 | Atelectasis | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | +0.0007 | +0.0000 | +0.0015 | 5 | 0.2031 | 1.0000 |
| C3 | Atelectasis | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0019 | -0.0005 | +0.0044 | 11 | 0.2331 | 1.0000 |
| C3 | Atelectasis | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0065 | -0.0112 | -0.0022 | 7 | 0.0275 | 1.0000 |
| C3 | Atelectasis | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0034 | +0.0010 | +0.0058 | 12 | 0.0354 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0014 | +0.0006 | 9 | 0.4865 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C7m_cv_select | rad-dino | 20 | +0.0006 | -0.0013 | +0.0025 | 14 | 0.6003 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0026 | +0.0010 | 10 | 0.6802 | 1.0000 |
| C3 | Atelectasis | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0018 | +0.0003 | +0.0031 | 15 | 0.0597 | 1.0000 |
| C3 | Atelectasis | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0017 | +0.0009 | 8 | 0.9683 | 1.0000 |
| C3 | Atelectasis | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | +0.0011 | -0.0011 | +0.0035 | 10 | 0.4548 | 1.0000 |
| C3 | Atelectasis | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | +0.0005 | -0.0005 | +0.0015 | 7 | 0.4426 | 1.0000 |
| C3 | Atelectasis | H7_cv_select | C7_cv_select | rad-dino | 20 | +0.0024 | +0.0009 | +0.0038 | 12 | 0.0185 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0023 | -0.0044 | -0.0002 | 7 | 0.0911 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0022 | -0.0000 | +0.0046 | 14 | 0.1507 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0016 | -0.0038 | +0.0004 | 7 | 0.2277 | 1.0000 |
| C3 | Atelectasis | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0029 | +0.0002 | +0.0058 | 14 | 0.1215 | 1.0000 |
| C3 | Atelectasis | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0007 | -0.0008 | +0.0023 | 12 | 0.5585 | 1.0000 |
| C3 | Atelectasis | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0007 | -0.0013 | +0.0027 | 11 | 0.5997 | 1.0000 |
| C3 | Atelectasis | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0069 | -0.0120 | -0.0023 | 8 | 0.0332 | 1.0000 |
| C3 | Atelectasis | H7_alignf | C7_alignf | rad-dino | 20 | +0.0024 | -0.0001 | +0.0052 | 12 | 0.1500 | 1.0000 |
| C3 | Atelectasis | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0026 | -0.0047 | -0.0005 | 8 | 0.0650 | 1.0000 |
| C3 | Atelectasis | HB_alignf | rbf_cv | rad-dino | 20 | +0.0004 | -0.0037 | +0.0052 | 8 | 0.8949 | 1.0000 |
| C3 | Atelectasis | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0003 | -0.0011 | +0.0005 | 7 | 0.6115 | 1.0000 |
| C3 | Atelectasis | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0018 | -0.0072 | +0.0038 | 6 | 0.5972 | 1.0000 |
| C3 | Cardiomegaly | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0029 | -0.0042 | -0.0016 | 4 | 0.0017 | 0.3545 |
| C3 | Cardiomegaly | HB_avg | C7m_avg | rad-dino | 20 | -0.0001 | -0.0020 | +0.0018 | 11 | 0.9305 | 1.0000 |
| C3 | Cardiomegaly | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0048 | -0.0063 | -0.0035 | 1 | 0.0000 | 0.0065 |
| C3 | Cardiomegaly | HB_avg | C7t_avg | rad-dino | 20 | -0.0012 | -0.0032 | +0.0009 | 9 | 0.3684 | 1.0000 |
| C3 | Cardiomegaly | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0019 | -0.0029 | -0.0009 | 3 | 0.0053 | 1.0000 |
| C3 | Cardiomegaly | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0011 | -0.0018 | -0.0003 | 4 | 0.0337 | 1.0000 |
| C3 | Cardiomegaly | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0098 | -0.0118 | -0.0079 | 0 | 0.0000 | 0.0005 |
| C3 | Cardiomegaly | H7_avg | C7_avg | rad-dino | 20 | -0.0023 | -0.0044 | -0.0001 | 8 | 0.1144 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0015 | -0.0031 | +0.0001 | 7 | 0.1663 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0028 | -0.0010 | +0.0066 | 11 | 0.2497 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0017 | -0.0034 | -0.0001 | 7 | 0.1111 | 1.0000 |
| C3 | Cardiomegaly | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0044 | +0.0006 | +0.0080 | 13 | 0.0713 | 1.0000 |
| C3 | Cardiomegaly | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0008 | +0.0004 | 5 | 0.5280 | 1.0000 |
| C3 | Cardiomegaly | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0016 | -0.0007 | +0.0041 | 7 | 0.2919 | 1.0000 |
| C3 | Cardiomegaly | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0108 | -0.0146 | -0.0071 | 4 | 0.0003 | 0.0701 |
| C3 | Cardiomegaly | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0067 | +0.0027 | +0.0106 | 13 | 0.0135 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0011 | +0.0008 | 11 | 0.7337 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0026 | -0.0049 | -0.0003 | 8 | 0.0920 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0013 | +0.0008 | 10 | 0.7227 | 1.0000 |
| C3 | Cardiomegaly | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0031 | -0.0057 | -0.0005 | 7 | 0.0757 | 1.0000 |
| C3 | Cardiomegaly | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0003 | -0.0010 | +0.0003 | 8 | 0.5390 | 1.0000 |
| C3 | Cardiomegaly | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0005 | -0.0024 | +0.0012 | 6 | 0.6636 | 1.0000 |
| C3 | Cardiomegaly | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0015 | -0.0026 | -0.0005 | 6 | 0.0329 | 1.0000 |
| C3 | Cardiomegaly | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0016 | -0.0043 | +0.0011 | 10 | 0.3721 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0018 | -0.0030 | -0.0006 | 5 | 0.0240 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0033 | +0.0007 | +0.0058 | 17 | 0.0535 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0004 | -0.0026 | +0.0021 | 7 | 0.8044 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0040 | +0.0009 | +0.0072 | 14 | 0.0574 | 1.0000 |
| C3 | Cardiomegaly | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0014 | -0.0003 | +0.0032 | 10 | 0.2231 | 1.0000 |
| C3 | Cardiomegaly | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0007 | -0.0019 | +0.0033 | 11 | 0.6727 | 1.0000 |
| C3 | Cardiomegaly | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0066 | -0.0100 | -0.0031 | 4 | 0.0078 | 1.0000 |
| C3 | Cardiomegaly | H7_alignf | C7_alignf | rad-dino | 20 | +0.0031 | -0.0003 | +0.0065 | 15 | 0.1617 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0017 | -0.0036 | +0.0002 | 5 | 0.1652 | 1.0000 |
| C3 | Cardiomegaly | HB_alignf | rbf_cv | rad-dino | 20 | -0.0043 | -0.0084 | -0.0003 | 7 | 0.1013 | 1.0000 |
| C3 | Cardiomegaly | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0001 | -0.0010 | +0.0012 | 10 | 0.9318 | 1.0000 |
| C3 | Cardiomegaly | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0076 | -0.0118 | -0.0033 | 4 | 0.0110 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0029 | -0.0049 | -0.0009 | 7 | 0.0301 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C7m_avg | rad-dino | 20 | +0.0002 | -0.0009 | +0.0015 | 12 | 0.7520 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0027 | -0.0045 | -0.0009 | 7 | 0.0298 | 1.0000 |
| C3 | Lung Opacity | HB_avg | C7t_avg | rad-dino | 20 | -0.0004 | -0.0018 | +0.0009 | 11 | 0.6310 | 1.0000 |
| C3 | Lung Opacity | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | +0.0002 | -0.0009 | +0.0013 | 11 | 0.7583 | 1.0000 |
| C3 | Lung Opacity | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0006 | -0.0016 | +0.0004 | 6 | 0.3059 | 1.0000 |
| C3 | Lung Opacity | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0065 | -0.0084 | -0.0044 | 2 | 0.0002 | 0.0423 |
| C3 | Lung Opacity | H7_avg | C7_avg | rad-dino | 20 | -0.0019 | -0.0035 | -0.0001 | 6 | 0.0845 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0003 | -0.0026 | +0.0022 | 8 | 0.8696 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0047 | +0.0009 | +0.0089 | 13 | 0.0653 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0029 | +0.0014 | 8 | 0.5725 | 1.0000 |
| C3 | Lung Opacity | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0067 | +0.0024 | +0.0112 | 15 | 0.0212 | 1.0000 |
| C3 | Lung Opacity | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0005 | -0.0019 | +0.0007 | 3 | 0.5469 | 1.0000 |
| C3 | Lung Opacity | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0020 | -0.0011 | +0.0056 | 11 | 0.4385 | 1.0000 |
| C3 | Lung Opacity | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0092 | -0.0128 | -0.0055 | 3 | 0.0009 | 0.2023 |
| C3 | Lung Opacity | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0093 | +0.0050 | +0.0142 | 14 | 0.0016 | 0.3336 |
| C3 | Lung Opacity | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0014 | +0.0011 | 10 | 0.8845 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0018 | -0.0043 | +0.0004 | 11 | 0.2195 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0020 | +0.0005 | 7 | 0.3472 | 1.0000 |
| C3 | Lung Opacity | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0016 | -0.0049 | +0.0015 | 10 | 0.4166 | 1.0000 |
| C3 | Lung Opacity | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0007 | -0.0017 | +0.0002 | 6 | 0.3048 | 1.0000 |
| C3 | Lung Opacity | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | +0.0002 | -0.0017 | +0.0022 | 4 | 0.8906 | 1.0000 |
| C3 | Lung Opacity | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | +0.0007 | -0.0012 | +0.0024 | 12 | 0.5680 | 1.0000 |
| C3 | Lung Opacity | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0010 | -0.0051 | +0.0024 | 10 | 0.7136 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0014 | -0.0035 | +0.0007 | 10 | 0.3115 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0017 | +0.0000 | +0.0035 | 13 | 0.1268 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0011 | -0.0012 | +0.0033 | 10 | 0.4662 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0063 | +0.0035 | +0.0091 | 15 | 0.0014 | 0.3004 |
| C3 | Lung Opacity | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0024 | +0.0006 | +0.0042 | 15 | 0.0433 | 1.0000 |
| C3 | Lung Opacity | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0046 | +0.0023 | +0.0069 | 15 | 0.0038 | 0.7905 |
| C3 | Lung Opacity | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0057 | -0.0092 | -0.0023 | 6 | 0.0130 | 1.0000 |
| C3 | Lung Opacity | H7_alignf | C7_alignf | rad-dino | 20 | +0.0064 | +0.0036 | +0.0093 | 16 | 0.0008 | 0.1792 |
| C3 | Lung Opacity | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0023 | -0.0050 | +0.0002 | 8 | 0.1686 | 1.0000 |
| C3 | Lung Opacity | HB_alignf | rbf_cv | rad-dino | 20 | -0.0026 | -0.0078 | +0.0026 | 9 | 0.4148 | 1.0000 |
| C3 | Lung Opacity | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0009 | -0.0032 | +0.0009 | 10 | 0.6204 | 1.0000 |
| C3 | Lung Opacity | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0043 | -0.0099 | +0.0014 | 9 | 0.2311 | 1.0000 |
| C3 | No Finding | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0012 | -0.0021 | -0.0004 | 6 | 0.0311 | 1.0000 |
| C3 | No Finding | HB_avg | C7m_avg | rad-dino | 20 | -0.0007 | -0.0021 | +0.0006 | 8 | 0.3996 | 1.0000 |
| C3 | No Finding | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0033 | -0.0045 | -0.0020 | 4 | 0.0004 | 0.0931 |
| C3 | No Finding | HB_avg | C7t_avg | rad-dino | 20 | -0.0015 | -0.0028 | -0.0002 | 7 | 0.0751 | 1.0000 |
| C3 | No Finding | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0020 | -0.0028 | -0.0013 | 4 | 0.0006 | 0.1291 |
| C3 | No Finding | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0008 | -0.0015 | -0.0001 | 8 | 0.0897 | 1.0000 |
| C3 | No Finding | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0056 | -0.0073 | -0.0039 | 4 | 0.0000 | 0.0092 |
| C3 | No Finding | H7_avg | C7_avg | rad-dino | 20 | -0.0026 | -0.0041 | -0.0010 | 4 | 0.0173 | 1.0000 |
| C3 | No Finding | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | +0.0018 | -0.0001 | +0.0035 | 15 | 0.1252 | 1.0000 |
| C3 | No Finding | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0010 | -0.0010 | +0.0030 | 11 | 0.4580 | 1.0000 |
| C3 | No Finding | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0005 | -0.0010 | +0.0019 | 12 | 0.5957 | 1.0000 |
| C3 | No Finding | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0004 | -0.0016 | +0.0025 | 11 | 0.7372 | 1.0000 |
| C3 | No Finding | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0013 | -0.0019 | -0.0007 | 4 | 0.0038 | 0.7905 |
| C3 | No Finding | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | -0.0005 | -0.0016 | +0.0004 | 11 | 0.4401 | 1.0000 |
| C3 | No Finding | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0106 | -0.0128 | -0.0085 | 0 | 0.0000 | 0.0005 |
| C3 | No Finding | H7_cka_select | C7_cka_select | rad-dino | 20 | -0.0005 | -0.0027 | +0.0018 | 10 | 0.7381 | 1.0000 |
| C3 | No Finding | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0006 | +0.0004 | 10 | 0.7972 | 1.0000 |
| C3 | No Finding | HB_cv_select | C7m_cv_select | rad-dino | 20 | +0.0027 | +0.0008 | +0.0047 | 13 | 0.0315 | 1.0000 |
| C3 | No Finding | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0007 | +0.0005 | 12 | 0.8689 | 1.0000 |
| C3 | No Finding | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0025 | +0.0006 | +0.0045 | 13 | 0.0558 | 1.0000 |
| C3 | No Finding | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | +0.0000 | -0.0002 | +0.0003 | 5 | 0.8926 | 1.0000 |
| C3 | No Finding | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0002 | -0.0008 | +0.0003 | 3 | 0.4932 | 1.0000 |
| C3 | No Finding | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0010 | -0.0023 | +0.0003 | 7 | 0.2282 | 1.0000 |
| C3 | No Finding | H7_cv_select | C7_cv_select | rad-dino | 20 | +0.0020 | -0.0001 | +0.0043 | 11 | 0.1508 | 1.0000 |
| C3 | No Finding | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0012 | -0.0032 | +0.0009 | 8 | 0.3857 | 1.0000 |
| C3 | No Finding | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0003 | -0.0019 | +0.0025 | 10 | 0.8147 | 1.0000 |
| C3 | No Finding | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0002 | -0.0020 | +0.0017 | 11 | 0.8680 | 1.0000 |
| C3 | No Finding | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0005 | -0.0019 | +0.0028 | 10 | 0.7521 | 1.0000 |
| C3 | No Finding | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0010 | +0.0004 | +0.0016 | 13 | 0.0133 | 1.0000 |
| C3 | No Finding | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0001 | -0.0005 | +0.0007 | 11 | 0.7366 | 1.0000 |
| C3 | No Finding | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0112 | -0.0136 | -0.0088 | 0 | 0.0000 | 0.0005 |
| C3 | No Finding | H7_alignf | C7_alignf | rad-dino | 20 | -0.0006 | -0.0026 | +0.0016 | 9 | 0.6507 | 1.0000 |
| C3 | No Finding | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0033 | -0.0050 | -0.0015 | 5 | 0.0075 | 1.0000 |
| C3 | No Finding | HB_alignf | rbf_cv | rad-dino | 20 | +0.0004 | -0.0022 | +0.0031 | 11 | 0.7991 | 1.0000 |
| C3 | No Finding | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0021 | -0.0034 | -0.0007 | 6 | 0.0250 | 1.0000 |
| C3 | No Finding | C7m_alignf | rbf_cv | rad-dino | 20 | +0.0001 | -0.0019 | +0.0021 | 11 | 0.9398 | 1.0000 |
| C3 | Pleural Effusion | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0037 | -0.0049 | -0.0025 | 2 | 0.0002 | 0.0450 |
| C3 | Pleural Effusion | HB_avg | C7m_avg | rad-dino | 20 | -0.0009 | -0.0021 | +0.0002 | 8 | 0.1851 | 1.0000 |
| C3 | Pleural Effusion | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0061 | -0.0079 | -0.0043 | 3 | 0.0000 | 0.0100 |
| C3 | Pleural Effusion | HB_avg | C7t_avg | rad-dino | 20 | -0.0016 | -0.0028 | -0.0003 | 7 | 0.0638 | 1.0000 |
| C3 | Pleural Effusion | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0024 | -0.0034 | -0.0013 | 4 | 0.0020 | 0.4237 |
| C3 | Pleural Effusion | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0006 | -0.0011 | -0.0001 | 6 | 0.0637 | 1.0000 |
| C3 | Pleural Effusion | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0094 | -0.0118 | -0.0071 | 1 | 0.0000 | 0.0009 |
| C3 | Pleural Effusion | H7_avg | C7_avg | rad-dino | 20 | -0.0020 | -0.0035 | -0.0004 | 6 | 0.0484 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0005 | -0.0012 | +0.0003 | 7 | 0.2809 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0020 | -0.0002 | +0.0042 | 12 | 0.1550 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0017 | +0.0005 | 8 | 0.3860 | 1.0000 |
| C3 | Pleural Effusion | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0022 | +0.0003 | +0.0042 | 14 | 0.0785 | 1.0000 |
| C3 | Pleural Effusion | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0009 | +0.0007 | 11 | 0.8177 | 1.0000 |
| C3 | Pleural Effusion | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0002 | -0.0007 | +0.0013 | 7 | 0.7246 | 1.0000 |
| C3 | Pleural Effusion | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0082 | -0.0108 | -0.0056 | 2 | 0.0001 | 0.0238 |
| C3 | Pleural Effusion | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0025 | +0.0000 | +0.0050 | 12 | 0.1324 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | +0.0003 | -0.0004 | +0.0010 | 11 | 0.5250 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0007 | -0.0019 | +0.0006 | 8 | 0.4128 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | +0.0005 | -0.0002 | +0.0013 | 11 | 0.2887 | 1.0000 |
| C3 | Pleural Effusion | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0017 | -0.0031 | -0.0002 | 5 | 0.0758 | 1.0000 |
| C3 | Pleural Effusion | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | +0.0002 | +0.0001 | +0.0004 | 10 | 0.0645 | 1.0000 |
| C3 | Pleural Effusion | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0010 | -0.0021 | -0.0001 | 5 | 0.1244 | 1.0000 |
| C3 | Pleural Effusion | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0018 | +0.0007 | 8 | 0.4781 | 1.0000 |
| C3 | Pleural Effusion | H7_cv_select | C7_cv_select | rad-dino | 20 | +0.0007 | -0.0004 | +0.0018 | 8 | 0.3005 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0004 | -0.0012 | +0.0003 | 8 | 0.3539 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0025 | +0.0015 | +0.0035 | 17 | 0.0008 | 0.1771 |
| C3 | Pleural Effusion | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0005 | -0.0016 | +0.0006 | 8 | 0.4417 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0019 | +0.0008 | +0.0029 | 17 | 0.0128 | 1.0000 |
| C3 | Pleural Effusion | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | -0.0001 | -0.0009 | +0.0006 | 11 | 0.8132 | 1.0000 |
| C3 | Pleural Effusion | C7m_alignf | C7tre_alignf | rad-dino | 20 | -0.0006 | -0.0013 | +0.0000 | 8 | 0.1475 | 1.0000 |
| C3 | Pleural Effusion | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0084 | -0.0110 | -0.0057 | 2 | 0.0001 | 0.0317 |
| C3 | Pleural Effusion | H7_alignf | C7_alignf | rad-dino | 20 | +0.0020 | +0.0004 | +0.0034 | 16 | 0.0423 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0004 | -0.0011 | +0.0003 | 8 | 0.3632 | 1.0000 |
| C3 | Pleural Effusion | HB_alignf | rbf_cv | rad-dino | 20 | -0.0044 | -0.0077 | -0.0012 | 8 | 0.0453 | 1.0000 |
| C3 | Pleural Effusion | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0000 | -0.0000 | +0.0000 | 4 | 0.4062 | 1.0000 |
| C3 | Pleural Effusion | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0069 | -0.0105 | -0.0035 | 4 | 0.0051 | 1.0000 |
| C3 | Support Devices | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0029 | -0.0039 | -0.0019 | 3 | 0.0002 | 0.0420 |
| C3 | Support Devices | HB_avg | C7m_avg | rad-dino | 20 | -0.0005 | -0.0015 | +0.0005 | 11 | 0.4576 | 1.0000 |
| C3 | Support Devices | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0047 | -0.0060 | -0.0033 | 2 | 0.0000 | 0.0078 |
| C3 | Support Devices | HB_avg | C7t_avg | rad-dino | 20 | -0.0004 | -0.0016 | +0.0007 | 10 | 0.5903 | 1.0000 |
| C3 | Support Devices | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0017 | -0.0024 | -0.0010 | 4 | 0.0012 | 0.2637 |
| C3 | Support Devices | C7m_avg | C7tre_avg | rad-dino | 20 | +0.0001 | -0.0006 | +0.0007 | 10 | 0.8366 | 1.0000 |
| C3 | Support Devices | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0066 | -0.0084 | -0.0049 | 1 | 0.0000 | 0.0033 |
| C3 | Support Devices | H7_avg | C7_avg | rad-dino | 20 | -0.0005 | -0.0017 | +0.0007 | 10 | 0.4991 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0008 | +0.0001 | 7 | 0.2143 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0030 | +0.0012 | +0.0049 | 14 | 0.0164 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0001 | -0.0006 | +0.0008 | 9 | 0.7819 | 1.0000 |
| C3 | Support Devices | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0034 | +0.0014 | +0.0055 | 14 | 0.0161 | 1.0000 |
| C3 | Support Devices | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | +0.0005 | +0.0000 | +0.0010 | 12 | 0.1301 | 1.0000 |
| C3 | Support Devices | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0004 | -0.0010 | +0.0017 | 3 | 0.8750 | 1.0000 |
| C3 | Support Devices | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0023 | -0.0039 | -0.0007 | 5 | 0.0351 | 1.0000 |
| C3 | Support Devices | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0034 | +0.0014 | +0.0054 | 16 | 0.0128 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0000 | -0.0004 | +0.0003 | 11 | 0.8622 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C7m_cv_select | rad-dino | 20 | +0.0032 | +0.0012 | +0.0053 | 15 | 0.0207 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0007 | +0.0002 | 8 | 0.4897 | 1.0000 |
| C3 | Support Devices | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0032 | +0.0011 | +0.0054 | 15 | 0.0280 | 1.0000 |
| C3 | Support Devices | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0006 | +0.0002 | 8 | 0.5122 | 1.0000 |
| C3 | Support Devices | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0000 | -0.0013 | +0.0011 | 8 | 0.9601 | 1.0000 |
| C3 | Support Devices | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0009 | +0.0006 | 8 | 0.7099 | 1.0000 |
| C3 | Support Devices | H7_cv_select | C7_cv_select | rad-dino | 20 | +0.0011 | -0.0001 | +0.0027 | 14 | 0.2319 | 1.0000 |
| C3 | Support Devices | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0003 | -0.0007 | +0.0001 | 8 | 0.2754 | 1.0000 |
| C3 | Support Devices | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0040 | +0.0028 | +0.0054 | 18 | 0.0001 | 0.0168 |
| C3 | Support Devices | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0002 | -0.0005 | +0.0008 | 9 | 0.6915 | 1.0000 |
| C3 | Support Devices | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0040 | +0.0026 | +0.0054 | 17 | 0.0002 | 0.0373 |
| C3 | Support Devices | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0004 | -0.0001 | +0.0010 | 12 | 0.1838 | 1.0000 |
| C3 | Support Devices | C7m_alignf | C7tre_alignf | rad-dino | 20 | -0.0001 | -0.0004 | +0.0002 | 8 | 0.6646 | 1.0000 |
| C3 | Support Devices | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0030 | -0.0045 | -0.0015 | 5 | 0.0063 | 1.0000 |
| C3 | Support Devices | H7_alignf | C7_alignf | rad-dino | 20 | +0.0034 | +0.0020 | +0.0048 | 17 | 0.0007 | 0.1526 |
| C3 | Support Devices | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0002 | -0.0007 | +0.0002 | 8 | 0.3375 | 1.0000 |
| C3 | Support Devices | HB_alignf | rbf_cv | rad-dino | 20 | -0.0030 | -0.0057 | -0.0002 | 8 | 0.0938 | 1.0000 |
| C3 | Support Devices | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0000 | -0.0000 | +0.0001 | 10 | 0.2418 | 1.0000 |
| C3 | Support Devices | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0070 | -0.0099 | -0.0041 | 3 | 0.0015 | 0.3166 |
| C3 | all six labels | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0024 | -0.0032 | -0.0017 | 3 | 0.0000 | 0.0065 |
| C3 | all six labels | HB_avg | C7m_avg | rad-dino | 20 | -0.0004 | -0.0010 | +0.0003 | 8 | 0.3839 | 1.0000 |
| C3 | all six labels | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0041 | -0.0049 | -0.0034 | 0 | 0.0000 | 0.0005 |
| C3 | all six labels | HB_avg | C7t_avg | rad-dino | 20 | -0.0010 | -0.0017 | -0.0004 | 4 | 0.0234 | 1.0000 |
| C3 | all six labels | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0017 | -0.0022 | -0.0012 | 2 | 0.0001 | 0.0168 |
| C3 | all six labels | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0006 | -0.0009 | -0.0004 | 4 | 0.0006 | 0.1280 |
| C3 | all six labels | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0072 | -0.0081 | -0.0065 | 0 | 0.0000 | 0.0005 |
| C3 | all six labels | H7_avg | C7_avg | rad-dino | 20 | -0.0019 | -0.0027 | -0.0010 | 4 | 0.0041 | 0.8307 |
| C3 | all six labels | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0012 | -0.0001 | 5 | 0.1072 | 1.0000 |
| C3 | all six labels | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0024 | +0.0009 | +0.0038 | 13 | 0.0147 | 1.0000 |
| C3 | all six labels | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0014 | -0.0002 | 6 | 0.0527 | 1.0000 |
| C3 | all six labels | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0033 | +0.0018 | +0.0047 | 16 | 0.0025 | 0.5181 |
| C3 | all six labels | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0004 | +0.0001 | 8 | 0.3836 | 1.0000 |
| C3 | all six labels | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0009 | +0.0002 | +0.0017 | 12 | 0.0686 | 1.0000 |
| C3 | all six labels | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0079 | -0.0090 | -0.0069 | 0 | 0.0000 | 0.0005 |
| C3 | all six labels | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0041 | +0.0027 | +0.0056 | 18 | 0.0003 | 0.0738 |
| C3 | all six labels | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0001 | -0.0005 | +0.0003 | 11 | 0.7243 | 1.0000 |
| C3 | all six labels | HB_cv_select | C7m_cv_select | rad-dino | 20 | +0.0002 | -0.0004 | +0.0010 | 12 | 0.5679 | 1.0000 |
| C3 | all six labels | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0008 | +0.0003 | 10 | 0.4744 | 1.0000 |
| C3 | all six labels | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0002 | -0.0007 | +0.0010 | 11 | 0.7556 | 1.0000 |
| C3 | all six labels | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0002 | -0.0005 | +0.0001 | 8 | 0.4090 | 1.0000 |
| C3 | all six labels | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0001 | -0.0007 | +0.0006 | 11 | 0.8440 | 1.0000 |
| C3 | all six labels | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0003 | -0.0008 | +0.0002 | 8 | 0.2864 | 1.0000 |
| C3 | all six labels | H7_cv_select | C7_cv_select | rad-dino | 20 | +0.0006 | -0.0002 | +0.0014 | 12 | 0.2113 | 1.0000 |
| C3 | all six labels | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0012 | -0.0017 | -0.0008 | 3 | 0.0002 | 0.0426 |
| C3 | all six labels | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0023 | +0.0014 | +0.0033 | 17 | 0.0014 | 0.3019 |
| C3 | all six labels | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0003 | -0.0011 | +0.0006 | 11 | 0.6338 | 1.0000 |
| C3 | all six labels | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0033 | +0.0020 | +0.0045 | 16 | 0.0009 | 0.2016 |
| C3 | all six labels | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0010 | +0.0003 | +0.0016 | 15 | 0.0228 | 1.0000 |
| C3 | all six labels | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0009 | +0.0001 | +0.0017 | 14 | 0.0851 | 1.0000 |
| C3 | all six labels | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0070 | -0.0081 | -0.0057 | 1 | 0.0000 | 0.0014 |
| C3 | all six labels | H7_alignf | C7_alignf | rad-dino | 20 | +0.0028 | +0.0015 | +0.0040 | 16 | 0.0034 | 0.6961 |
| C3 | all six labels | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0018 | -0.0024 | -0.0012 | 3 | 0.0001 | 0.0168 |
| C3 | all six labels | HB_alignf | rbf_cv | rad-dino | 20 | -0.0023 | -0.0036 | -0.0009 | 5 | 0.0156 | 1.0000 |
| C3 | all six labels | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0005 | -0.0010 | -0.0001 | 7 | 0.0714 | 1.0000 |
| C3 | all six labels | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0046 | -0.0062 | -0.0030 | 3 | 0.0003 | 0.0724 |
| C2 | 100 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0015 | -0.0047 | +0.0019 | 9 | 0.4857 | 1.0000 |
| C2 | 100 | HB_avg | C7m_avg | rad-dino | 20 | -0.0030 | -0.0063 | +0.0002 | 7 | 0.1546 | 1.0000 |
| C2 | 100 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0077 | -0.0127 | -0.0030 | 7 | 0.0174 | 1.0000 |
| C2 | 100 | HB_avg | C7t_avg | rad-dino | 20 | -0.0087 | -0.0129 | -0.0045 | 3 | 0.0027 | 0.4504 |
| C2 | 100 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0063 | -0.0091 | -0.0036 | 4 | 0.0012 | 0.1997 |
| C2 | 100 | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0056 | -0.0080 | -0.0034 | 3 | 0.0005 | 0.0883 |
| C2 | 100 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0127 | -0.0183 | -0.0072 | 6 | 0.0014 | 0.2382 |
| C2 | 100 | H7_avg | C7_avg | rad-dino | 20 | -0.0135 | -0.0192 | -0.0085 | 3 | 0.0001 | 0.0143 |
| C2 | 100 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0021 | -0.0080 | +0.0040 | 7 | 0.5690 | 1.0000 |
| C2 | 100 | HB_cka_select | C7m_cka_select | rad-dino | 20 | -0.0016 | -0.0089 | +0.0061 | 7 | 0.7397 | 1.0000 |
| C2 | 100 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0059 | -0.0122 | +0.0008 | 8 | 0.1652 | 1.0000 |
| C2 | 100 | HB_cka_select | C7t_cka_select | rad-dino | 20 | -0.0048 | -0.0151 | +0.0052 | 9 | 0.4483 | 1.0000 |
| C2 | 100 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0037 | -0.0087 | +0.0010 | 7 | 0.2392 | 1.0000 |
| C2 | 100 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | -0.0033 | -0.0102 | +0.0030 | 10 | 0.4396 | 1.0000 |
| C2 | 100 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0065 | -0.0121 | -0.0003 | 4 | 0.0953 | 1.0000 |
| C2 | 100 | H7_cka_select | C7_cka_select | rad-dino | 20 | -0.0067 | -0.0157 | +0.0024 | 9 | 0.2418 | 1.0000 |
| C2 | 100 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | +0.0014 | -0.0065 | +0.0089 | 11 | 0.7824 | 1.0000 |
| C2 | 100 | HB_cv_select | C7m_cv_select | rad-dino | 20 | +0.0007 | -0.0083 | +0.0106 | 8 | 0.9070 | 1.0000 |
| C2 | 100 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0084 | +0.0078 | 8 | 0.9347 | 1.0000 |
| C2 | 100 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0008 | -0.0094 | +0.0084 | 6 | 0.8916 | 1.0000 |
| C2 | 100 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0018 | -0.0037 | +0.0001 | 7 | 0.1548 | 1.0000 |
| C2 | 100 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0015 | -0.0045 | +0.0016 | 5 | 0.4426 | 1.0000 |
| C2 | 100 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0008 | -0.0080 | +0.0059 | 10 | 0.8481 | 1.0000 |
| C2 | 100 | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0042 | -0.0111 | +0.0028 | 6 | 0.3612 | 1.0000 |
| C2 | 100 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0047 | -0.0094 | +0.0002 | 7 | 0.1313 | 1.0000 |
| C2 | 100 | HB_alignf | C7m_alignf | rad-dino | 20 | -0.0035 | -0.0101 | +0.0026 | 8 | 0.4193 | 1.0000 |
| C2 | 100 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0046 | -0.0096 | +0.0008 | 6 | 0.1609 | 1.0000 |
| C2 | 100 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0003 | -0.0079 | +0.0087 | 12 | 0.9519 | 1.0000 |
| C2 | 100 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0000 | -0.0033 | +0.0032 | 13 | 0.9851 | 1.0000 |
| C2 | 100 | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0038 | -0.0015 | +0.0089 | 11 | 0.2592 | 1.0000 |
| C2 | 100 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0052 | -0.0094 | -0.0012 | 7 | 0.0504 | 1.0000 |
| C2 | 100 | H7_alignf | C7_alignf | rad-dino | 20 | -0.0022 | -0.0081 | +0.0033 | 10 | 0.5447 | 1.0000 |
| C2 | 100 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0007 | -0.0097 | +0.0114 | 8 | 0.9154 | 1.0000 |
| C2 | 100 | HB_alignf | rbf_cv | rad-dino | 20 | -0.0149 | -0.0265 | -0.0031 | 3 | 0.0583 | 1.0000 |
| C2 | 100 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | +0.0054 | -0.0036 | +0.0147 | 11 | 0.3718 | 1.0000 |
| C2 | 100 | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0114 | -0.0210 | -0.0014 | 7 | 0.0782 | 1.0000 |
| C2 | 200 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0029 | -0.0053 | -0.0006 | 7 | 0.0682 | 1.0000 |
| C2 | 200 | HB_avg | C7m_avg | rad-dino | 20 | -0.0047 | -0.0091 | -0.0011 | 8 | 0.0424 | 1.0000 |
| C2 | 200 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0061 | -0.0104 | -0.0021 | 7 | 0.0266 | 1.0000 |
| C2 | 200 | HB_avg | C7t_avg | rad-dino | 20 | -0.0105 | -0.0177 | -0.0052 | 5 | 0.0006 | 0.1092 |
| C2 | 200 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0032 | -0.0056 | -0.0010 | 7 | 0.0293 | 1.0000 |
| C2 | 200 | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0058 | -0.0086 | -0.0032 | 4 | 0.0003 | 0.0481 |
| C2 | 200 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0097 | -0.0158 | -0.0040 | 5 | 0.0163 | 1.0000 |
| C2 | 200 | H7_avg | C7_avg | rad-dino | 20 | -0.0156 | -0.0228 | -0.0091 | 4 | 0.0001 | 0.0130 |
| C2 | 200 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0010 | -0.0063 | +0.0053 | 6 | 0.8089 | 1.0000 |
| C2 | 200 | HB_cka_select | C7m_cka_select | rad-dino | 20 | -0.0071 | -0.0148 | +0.0006 | 7 | 0.1527 | 1.0000 |
| C2 | 200 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0106 | -0.0182 | -0.0028 | 7 | 0.0426 | 1.0000 |
| C2 | 200 | HB_cka_select | C7t_cka_select | rad-dino | 20 | -0.0014 | -0.0106 | +0.0076 | 10 | 0.8066 | 1.0000 |
| C2 | 200 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0096 | -0.0163 | -0.0033 | 8 | 0.0286 | 1.0000 |
| C2 | 200 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0057 | +0.0004 | +0.0116 | 10 | 0.1195 | 1.0000 |
| C2 | 200 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0092 | -0.0158 | -0.0026 | 8 | 0.0420 | 1.0000 |
| C2 | 200 | H7_cka_select | C7_cka_select | rad-dino | 20 | -0.0040 | -0.0119 | +0.0034 | 9 | 0.4168 | 1.0000 |
| C2 | 200 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0051 | -0.0118 | +0.0014 | 4 | 0.2233 | 1.0000 |
| C2 | 200 | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0074 | -0.0164 | +0.0024 | 6 | 0.2277 | 1.0000 |
| C2 | 200 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0052 | -0.0116 | +0.0015 | 5 | 0.2268 | 1.0000 |
| C2 | 200 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0070 | -0.0161 | +0.0030 | 7 | 0.2538 | 1.0000 |
| C2 | 200 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0000 | -0.0018 | +0.0018 | 9 | 0.9859 | 1.0000 |
| C2 | 200 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | +0.0004 | -0.0018 | +0.0026 | 8 | 0.8058 | 1.0000 |
| C2 | 200 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0058 | -0.0136 | +0.0014 | 10 | 0.2359 | 1.0000 |
| C2 | 200 | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0013 | -0.0071 | +0.0051 | 6 | 0.7409 | 1.0000 |
| C2 | 200 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0044 | -0.0071 | -0.0016 | 6 | 0.0191 | 1.0000 |
| C2 | 200 | HB_alignf | C7m_alignf | rad-dino | 20 | -0.0033 | -0.0084 | +0.0018 | 9 | 0.3135 | 1.0000 |
| C2 | 200 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | -0.0061 | -0.0111 | -0.0015 | 7 | 0.0535 | 1.0000 |
| C2 | 200 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0003 | -0.0078 | +0.0084 | 10 | 0.9548 | 1.0000 |
| C2 | 200 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | -0.0017 | -0.0055 | +0.0021 | 10 | 0.4990 | 1.0000 |
| C2 | 200 | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0036 | -0.0020 | +0.0099 | 11 | 0.3538 | 1.0000 |
| C2 | 200 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0054 | -0.0104 | -0.0008 | 7 | 0.0882 | 1.0000 |
| C2 | 200 | H7_alignf | C7_alignf | rad-dino | 20 | -0.0011 | -0.0071 | +0.0053 | 9 | 0.7768 | 1.0000 |
| C2 | 200 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0097 | -0.0200 | -0.0003 | 7 | 0.1310 | 1.0000 |
| C2 | 200 | HB_alignf | rbf_cv | rad-dino | 20 | -0.0143 | -0.0252 | -0.0030 | 7 | 0.0542 | 1.0000 |
| C2 | 200 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0053 | -0.0142 | +0.0033 | 9 | 0.3578 | 1.0000 |
| C2 | 200 | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0110 | -0.0218 | -0.0000 | 5 | 0.1188 | 1.0000 |
| C2 | 283 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0030 | -0.0050 | -0.0010 | 5 | 0.0273 | 1.0000 |
| C2 | 283 | HB_avg | C7m_avg | rad-dino | 20 | -0.0034 | -0.0069 | -0.0005 | 8 | 0.0767 | 1.0000 |
| C2 | 283 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0069 | -0.0100 | -0.0037 | 3 | 0.0030 | 0.4873 |
| C2 | 283 | HB_avg | C7t_avg | rad-dino | 20 | -0.0061 | -0.0103 | -0.0027 | 4 | 0.0065 | 1.0000 |
| C2 | 283 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0039 | -0.0058 | -0.0020 | 4 | 0.0027 | 0.4497 |
| C2 | 283 | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0027 | -0.0042 | -0.0012 | 5 | 0.0095 | 1.0000 |
| C2 | 283 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0108 | -0.0154 | -0.0060 | 3 | 0.0021 | 0.3454 |
| C2 | 283 | H7_avg | C7_avg | rad-dino | 20 | -0.0096 | -0.0138 | -0.0056 | 4 | 0.0002 | 0.0416 |
| C2 | 283 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0035 | -0.0092 | +0.0023 | 8 | 0.3449 | 1.0000 |
| C2 | 283 | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0014 | -0.0058 | +0.0082 | 9 | 0.7565 | 1.0000 |
| C2 | 283 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | -0.0074 | -0.0133 | -0.0016 | 6 | 0.0517 | 1.0000 |
| C2 | 283 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0054 | -0.0033 | +0.0143 | 11 | 0.3357 | 1.0000 |
| C2 | 283 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | -0.0039 | -0.0103 | +0.0022 | 8 | 0.3427 | 1.0000 |
| C2 | 283 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0041 | -0.0013 | +0.0097 | 13 | 0.2459 | 1.0000 |
| C2 | 283 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | -0.0029 | -0.0092 | +0.0029 | 10 | 0.4565 | 1.0000 |
| C2 | 283 | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0060 | -0.0028 | +0.0148 | 8 | 0.2876 | 1.0000 |
| C2 | 283 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0021 | -0.0080 | +0.0046 | 8 | 0.6153 | 1.0000 |
| C2 | 283 | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0059 | -0.0156 | +0.0027 | 11 | 0.3537 | 1.0000 |
| C2 | 283 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0055 | -0.0111 | -0.0003 | 7 | 0.1198 | 1.0000 |
| C2 | 283 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0083 | -0.0183 | +0.0009 | 7 | 0.1980 | 1.0000 |
| C2 | 283 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0035 | -0.0081 | +0.0008 | 5 | 0.2470 | 1.0000 |
| C2 | 283 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0024 | -0.0050 | -0.0000 | 7 | 0.1449 | 1.0000 |
| C2 | 283 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0006 | -0.0048 | +0.0035 | 11 | 0.8238 | 1.0000 |
| C2 | 283 | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0036 | -0.0093 | +0.0015 | 6 | 0.3173 | 1.0000 |
| C2 | 283 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0011 | -0.0043 | +0.0023 | 9 | 0.5920 | 1.0000 |
| C2 | 283 | HB_alignf | C7m_alignf | rad-dino | 20 | +0.0003 | -0.0039 | +0.0045 | 10 | 0.9030 | 1.0000 |
| C2 | 283 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0012 | -0.0041 | +0.0065 | 10 | 0.7137 | 1.0000 |
| C2 | 283 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0057 | -0.0005 | +0.0119 | 11 | 0.1621 | 1.0000 |
| C2 | 283 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0023 | -0.0016 | +0.0062 | 12 | 0.3425 | 1.0000 |
| C2 | 283 | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0054 | -0.0001 | +0.0114 | 12 | 0.1523 | 1.0000 |
| C2 | 283 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | -0.0032 | -0.0077 | +0.0014 | 7 | 0.2808 | 1.0000 |
| C2 | 283 | H7_alignf | C7_alignf | rad-dino | 20 | +0.0018 | -0.0031 | +0.0068 | 10 | 0.5737 | 1.0000 |
| C2 | 283 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0084 | -0.0168 | -0.0003 | 8 | 0.1156 | 1.0000 |
| C2 | 283 | HB_alignf | rbf_cv | rad-dino | 20 | -0.0174 | -0.0265 | -0.0087 | 4 | 0.0044 | 0.7071 |
| C2 | 283 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0072 | -0.0151 | +0.0001 | 10 | 0.1436 | 1.0000 |
| C2 | 283 | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0178 | -0.0278 | -0.0082 | 6 | 0.0072 | 1.0000 |
| C2 | 400 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0031 | -0.0054 | -0.0006 | 6 | 0.0641 | 1.0000 |
| C2 | 400 | HB_avg | C7m_avg | rad-dino | 20 | -0.0019 | -0.0035 | -0.0004 | 7 | 0.0596 | 1.0000 |
| C2 | 400 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0056 | -0.0084 | -0.0027 | 4 | 0.0055 | 0.8700 |
| C2 | 400 | HB_avg | C7t_avg | rad-dino | 20 | -0.0042 | -0.0064 | -0.0020 | 4 | 0.0060 | 0.9412 |
| C2 | 400 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0026 | -0.0040 | -0.0011 | 7 | 0.0099 | 1.0000 |
| C2 | 400 | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0023 | -0.0036 | -0.0011 | 5 | 0.0091 | 1.0000 |
| C2 | 400 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0093 | -0.0132 | -0.0054 | 4 | 0.0017 | 0.2935 |
| C2 | 400 | H7_avg | C7_avg | rad-dino | 20 | -0.0082 | -0.0109 | -0.0054 | 2 | 0.0002 | 0.0336 |
| C2 | 400 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0031 | -0.0089 | +0.0026 | 9 | 0.3930 | 1.0000 |
| C2 | 400 | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0004 | -0.0040 | +0.0053 | 8 | 0.8908 | 1.0000 |
| C2 | 400 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0036 | -0.0028 | +0.0094 | 13 | 0.3486 | 1.0000 |
| C2 | 400 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0059 | +0.0001 | +0.0122 | 12 | 0.1408 | 1.0000 |
| C2 | 400 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | +0.0067 | +0.0030 | +0.0105 | 15 | 0.0104 | 1.0000 |
| C2 | 400 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0055 | +0.0017 | +0.0093 | 14 | 0.0289 | 1.0000 |
| C2 | 400 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | +0.0029 | -0.0027 | +0.0082 | 12 | 0.4089 | 1.0000 |
| C2 | 400 | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0051 | -0.0004 | +0.0113 | 10 | 0.2006 | 1.0000 |
| C2 | 400 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | +0.0014 | -0.0048 | +0.0082 | 11 | 0.7477 | 1.0000 |
| C2 | 400 | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0016 | -0.0047 | +0.0018 | 8 | 0.4469 | 1.0000 |
| C2 | 400 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0039 | -0.0095 | +0.0025 | 7 | 0.3362 | 1.0000 |
| C2 | 400 | HB_cv_select | C7t_cv_select | rad-dino | 20 | -0.0025 | -0.0063 | +0.0010 | 9 | 0.2903 | 1.0000 |
| C2 | 400 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0053 | -0.0091 | -0.0017 | 6 | 0.0248 | 1.0000 |
| C2 | 400 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | -0.0009 | -0.0033 | +0.0015 | 7 | 0.5585 | 1.0000 |
| C2 | 400 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0017 | -0.0059 | +0.0024 | 8 | 0.5245 | 1.0000 |
| C2 | 400 | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0012 | -0.0053 | +0.0029 | 8 | 0.6249 | 1.0000 |
| C2 | 400 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0021 | -0.0043 | +0.0004 | 5 | 0.1687 | 1.0000 |
| C2 | 400 | HB_alignf | C7m_alignf | rad-dino | 20 | -0.0022 | -0.0044 | +0.0000 | 6 | 0.1324 | 1.0000 |
| C2 | 400 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0042 | +0.0009 | +0.0078 | 14 | 0.0688 | 1.0000 |
| C2 | 400 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0070 | +0.0019 | +0.0126 | 13 | 0.0446 | 1.0000 |
| C2 | 400 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0063 | +0.0039 | +0.0088 | 16 | 0.0006 | 0.1082 |
| C2 | 400 | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0092 | +0.0036 | +0.0156 | 15 | 0.0105 | 1.0000 |
| C2 | 400 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | +0.0001 | -0.0032 | +0.0036 | 7 | 0.9624 | 1.0000 |
| C2 | 400 | H7_alignf | C7_alignf | rad-dino | 20 | +0.0028 | -0.0012 | +0.0069 | 12 | 0.2753 | 1.0000 |
| C2 | 400 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0104 | -0.0190 | -0.0014 | 6 | 0.0713 | 1.0000 |
| C2 | 400 | HB_alignf | rbf_cv | rad-dino | 20 | -0.0105 | -0.0169 | -0.0052 | 4 | 0.0019 | 0.3249 |
| C2 | 400 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0083 | -0.0160 | -0.0002 | 8 | 0.1126 | 1.0000 |
| C2 | 400 | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0083 | -0.0148 | -0.0022 | 8 | 0.0401 | 1.0000 |
| C2 | 600 | HB_avg | C7m_avg | medsiglip-448-v2 | 20 | -0.0014 | -0.0030 | +0.0003 | 6 | 0.2080 | 1.0000 |
| C2 | 600 | HB_avg | C7m_avg | rad-dino | 20 | -0.0007 | -0.0023 | +0.0009 | 9 | 0.4594 | 1.0000 |
| C2 | 600 | HB_avg | C7t_avg | medsiglip-448-v2 | 20 | -0.0042 | -0.0069 | -0.0016 | 4 | 0.0167 | 1.0000 |
| C2 | 600 | HB_avg | C7t_avg | rad-dino | 20 | -0.0019 | -0.0040 | +0.0001 | 8 | 0.1504 | 1.0000 |
| C2 | 600 | C7m_avg | C7tre_avg | medsiglip-448-v2 | 20 | -0.0029 | -0.0042 | -0.0016 | 3 | 0.0002 | 0.0365 |
| C2 | 600 | C7m_avg | C7tre_avg | rad-dino | 20 | -0.0011 | -0.0022 | -0.0001 | 7 | 0.0889 | 1.0000 |
| C2 | 600 | H7_avg | C7_avg | medsiglip-448-v2 | 20 | -0.0070 | -0.0107 | -0.0036 | 5 | 0.0040 | 0.6421 |
| C2 | 600 | H7_avg | C7_avg | rad-dino | 20 | -0.0047 | -0.0071 | -0.0023 | 6 | 0.0048 | 0.7645 |
| C2 | 600 | HB_cka_select | C7m_cka_select | medsiglip-448-v2 | 20 | -0.0031 | -0.0081 | +0.0014 | 10 | 0.3153 | 1.0000 |
| C2 | 600 | HB_cka_select | C7m_cka_select | rad-dino | 20 | +0.0018 | -0.0015 | +0.0059 | 8 | 0.5818 | 1.0000 |
| C2 | 600 | HB_cka_select | C7t_cka_select | medsiglip-448-v2 | 20 | +0.0046 | +0.0007 | +0.0084 | 11 | 0.0769 | 1.0000 |
| C2 | 600 | HB_cka_select | C7t_cka_select | rad-dino | 20 | +0.0063 | +0.0018 | +0.0114 | 12 | 0.0523 | 1.0000 |
| C2 | 600 | C7m_cka_select | C7tre_cka_select | medsiglip-448-v2 | 20 | +0.0077 | +0.0041 | +0.0119 | 15 | 0.0008 | 0.1416 |
| C2 | 600 | C7m_cka_select | C7tre_cka_select | rad-dino | 20 | +0.0045 | -0.0002 | +0.0096 | 9 | 0.1616 | 1.0000 |
| C2 | 600 | H7_cka_select | C7_cka_select | medsiglip-448-v2 | 20 | +0.0048 | +0.0005 | +0.0092 | 11 | 0.0989 | 1.0000 |
| C2 | 600 | H7_cka_select | C7_cka_select | rad-dino | 20 | +0.0020 | -0.0030 | +0.0073 | 9 | 0.5454 | 1.0000 |
| C2 | 600 | HB_cv_select | C7m_cv_select | medsiglip-448-v2 | 20 | -0.0004 | -0.0038 | +0.0029 | 10 | 0.8335 | 1.0000 |
| C2 | 600 | HB_cv_select | C7m_cv_select | rad-dino | 20 | -0.0010 | -0.0031 | +0.0010 | 9 | 0.4524 | 1.0000 |
| C2 | 600 | HB_cv_select | C7t_cv_select | medsiglip-448-v2 | 20 | -0.0044 | -0.0093 | +0.0003 | 7 | 0.1591 | 1.0000 |
| C2 | 600 | HB_cv_select | C7t_cv_select | rad-dino | 20 | +0.0001 | -0.0016 | +0.0019 | 10 | 0.9067 | 1.0000 |
| C2 | 600 | C7m_cv_select | C7tre_cv_select | medsiglip-448-v2 | 20 | -0.0039 | -0.0075 | -0.0008 | 5 | 0.0788 | 1.0000 |
| C2 | 600 | C7m_cv_select | C7tre_cv_select | rad-dino | 20 | +0.0011 | -0.0011 | +0.0034 | 8 | 0.4249 | 1.0000 |
| C2 | 600 | H7_cv_select | C7_cv_select | medsiglip-448-v2 | 20 | -0.0012 | -0.0066 | +0.0041 | 9 | 0.7342 | 1.0000 |
| C2 | 600 | H7_cv_select | C7_cv_select | rad-dino | 20 | -0.0007 | -0.0024 | +0.0012 | 6 | 0.5607 | 1.0000 |
| C2 | 600 | HB_alignf | C7m_alignf | medsiglip-448-v2 | 20 | -0.0014 | -0.0034 | +0.0007 | 10 | 0.2967 | 1.0000 |
| C2 | 600 | HB_alignf | C7m_alignf | rad-dino | 20 | -0.0021 | -0.0038 | -0.0004 | 4 | 0.0673 | 1.0000 |
| C2 | 600 | HB_alignf | C7t_alignf | medsiglip-448-v2 | 20 | +0.0031 | -0.0004 | +0.0069 | 11 | 0.1722 | 1.0000 |
| C2 | 600 | HB_alignf | C7t_alignf | rad-dino | 20 | +0.0071 | +0.0025 | +0.0123 | 13 | 0.0300 | 1.0000 |
| C2 | 600 | C7m_alignf | C7tre_alignf | medsiglip-448-v2 | 20 | +0.0045 | +0.0016 | +0.0075 | 15 | 0.0231 | 1.0000 |
| C2 | 600 | C7m_alignf | C7tre_alignf | rad-dino | 20 | +0.0092 | +0.0045 | +0.0143 | 14 | 0.0029 | 0.4654 |
| C2 | 600 | H7_alignf | C7_alignf | medsiglip-448-v2 | 20 | +0.0013 | -0.0026 | +0.0052 | 11 | 0.5943 | 1.0000 |
| C2 | 600 | H7_alignf | C7_alignf | rad-dino | 20 | +0.0029 | -0.0014 | +0.0078 | 11 | 0.3185 | 1.0000 |
| C2 | 600 | HB_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0077 | -0.0147 | -0.0009 | 6 | 0.0956 | 1.0000 |
| C2 | 600 | HB_alignf | rbf_cv | rad-dino | 20 | -0.0062 | -0.0097 | -0.0029 | 4 | 0.0079 | 1.0000 |
| C2 | 600 | C7m_alignf | rbf_cv | medsiglip-448-v2 | 20 | -0.0063 | -0.0129 | -0.0003 | 8 | 0.1347 | 1.0000 |
| C2 | 600 | C7m_alignf | rbf_cv | rad-dino | 20 | -0.0041 | -0.0073 | -0.0008 | 8 | 0.0492 | 1.0000 |

## Decision rule of RUNBOOK.md row H2, applied mechanically

HB_alignf minus C7m_alignf on the main label (q 4-12 and q 64-256, MedSigLIP and RAD-DINO): [-0.0004, 0.0004, 0.0022, 0.0018]; C3 RAD-DINO mean over the six labels: +0.0023 (per label: [0.0022, 0.0033, 0.0017, 0.0003, 0.0025, 0.004]). Verdict: **unresolved (between the two pre-specified outcomes)**.

## Correlation across experiments of the per-seed RAD-DINO effect HB_alignf minus C7t_alignf (Pearson over the 20 seeds; B, C2 and C3 use the same 20 splits)

            B q 4-12  B q 64-256  C2 n=400  C2 n=600
B q 4-12        1.00        0.19      0.78      0.63
B q 64-256      0.19        1.00      0.21      0.44
C2 n=400        0.78        0.21      1.00      0.73
C2 n=600        0.63        0.44      0.73      1.00

Mean correlation between the six C3 labels: 0.14; B q 4-12 with C2 n=400: 0.78, with C2 n=600: 0.63.
