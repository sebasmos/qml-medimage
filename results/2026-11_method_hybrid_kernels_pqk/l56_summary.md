# L56 summary: supervised projections instead of PCA (reading of RUNBOOK row L56)

Runs: 400 of 400. Mean AUC differences over the 20 seeds (mean over the q of the cell); SC = ahead if mean >= +0.002, 95 percent interval above 0 and Holm p < 0.05 over the cells of that contrast (aggregates only).

## variant pls: **quantum gap opens**; quantum benefits more in 9 cells

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| D[rbf_cv] pls minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0234 | [+0.0133, +0.0336] | ahead |
| D[rbf_cv] pls minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0898 | [-0.1049, -0.0747] | behind |
| D[rbf_cv] pls minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0959 | [-0.1150, -0.0769] | behind |
| D[rbf_cv] pls minus PCA | rad-dino | small(4,8,12) | 20 | -0.0178 | [-0.0383, +0.0027] | tied |
| D[rbf_cv] pls minus PCA | rad-dino | q64 | 20 | -0.0858 | [-0.1028, -0.0688] | behind |
| D[rbf_cv] pls minus PCA | rad-dino | q128 | 20 | -0.0723 | [-0.0881, -0.0564] | behind |
| D[pqk_cv] pls minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0293 | [+0.0202, +0.0383] | ahead |
| D[pqk_cv] pls minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0851 | [-0.1015, -0.0688] | behind |
| D[pqk_cv] pls minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0872 | [-0.1044, -0.0700] | behind |
| D[pqk_cv] pls minus PCA | rad-dino | small(4,8,12) | 20 | -0.0123 | [-0.0329, +0.0084] | tied |
| D[pqk_cv] pls minus PCA | rad-dino | q64 | 20 | -0.0776 | [-0.0951, -0.0602] | behind |
| D[pqk_cv] pls minus PCA | rad-dino | q128 | 20 | -0.0646 | [-0.0795, -0.0498] | behind |
| D[fid_cv] pls minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0241 | [+0.0141, +0.0340] | ahead |
| D[fid_cv] pls minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0906 | [-0.1069, -0.0742] | behind |
| D[fid_cv] pls minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0890 | [-0.1073, -0.0706] | behind |
| D[fid_cv] pls minus PCA | rad-dino | small(4,8,12) | 20 | -0.0170 | [-0.0377, +0.0038] | tied |
| D[fid_cv] pls minus PCA | rad-dino | q64 | 20 | -0.0809 | [-0.0988, -0.0629] | behind |
| D[fid_cv] pls minus PCA | rad-dino | q128 | 20 | -0.0678 | [-0.0838, -0.0519] | behind |
| D[HB_alignf] pls minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0343 | [+0.0256, +0.0430] | ahead |
| D[HB_alignf] pls minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0867 | [-0.1021, -0.0713] | behind |
| D[HB_alignf] pls minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0885 | [-0.1054, -0.0715] | behind |
| D[HB_alignf] pls minus PCA | rad-dino | small(4,8,12) | 20 | -0.0146 | [-0.0351, +0.0059] | tied |
| D[HB_alignf] pls minus PCA | rad-dino | q64 | 20 | -0.0791 | [-0.0966, -0.0616] | behind |
| D[HB_alignf] pls minus PCA | rad-dino | q128 | 20 | -0.0664 | [-0.0814, -0.0515] | behind |
| D[C7t_alignf] pls minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0279 | [+0.0187, +0.0370] | ahead |
| D[C7t_alignf] pls minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0936 | [-0.1074, -0.0798] | behind |
| D[C7t_alignf] pls minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0973 | [-0.1146, -0.0800] | behind |
| D[C7t_alignf] pls minus PCA | rad-dino | small(4,8,12) | 20 | -0.0157 | [-0.0363, +0.0050] | tied |
| D[C7t_alignf] pls minus PCA | rad-dino | q64 | 20 | -0.0928 | [-0.1107, -0.0748] | behind |
| D[C7t_alignf] pls minus PCA | rad-dino | q128 | 20 | -0.0801 | [-0.0967, -0.0634] | behind |
| D[pqk_cv] minus D[rbf_cv] | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0058 | [+0.0026, +0.0091] | ahead |
| D[pqk_cv] minus D[rbf_cv] | medsiglip-448-v2 | q64 | 20 | +0.0047 | [+0.0012, +0.0081] | ahead |
| D[pqk_cv] minus D[rbf_cv] | medsiglip-448-v2 | q128 | 20 | +0.0087 | [+0.0045, +0.0129] | ahead |
| D[pqk_cv] minus D[rbf_cv] | rad-dino | small(4,8,12) | 20 | +0.0056 | [+0.0027, +0.0084] | ahead |
| D[pqk_cv] minus D[rbf_cv] | rad-dino | q64 | 20 | +0.0082 | [+0.0042, +0.0121] | ahead |
| D[pqk_cv] minus D[rbf_cv] | rad-dino | q128 | 20 | +0.0076 | [+0.0031, +0.0121] | ahead |
| D[fid_cv] minus D[rbf_cv] | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0006 | [-0.0004, +0.0017] | tied |
| D[fid_cv] minus D[rbf_cv] | medsiglip-448-v2 | q64 | 20 | -0.0008 | [-0.0035, +0.0020] | tied |
| D[fid_cv] minus D[rbf_cv] | medsiglip-448-v2 | q128 | 20 | +0.0069 | [+0.0032, +0.0107] | ahead |
| D[fid_cv] minus D[rbf_cv] | rad-dino | small(4,8,12) | 20 | +0.0008 | [-0.0006, +0.0023] | tied |
| D[fid_cv] minus D[rbf_cv] | rad-dino | q64 | 20 | +0.0049 | [+0.0021, +0.0078] | ahead |
| D[fid_cv] minus D[rbf_cv] | rad-dino | q128 | 20 | +0.0044 | [+0.0015, +0.0073] | ahead |
| gap pls: pqk_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0024 | [+0.0011, +0.0037] | ahead |
| gap pls: pqk_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | +0.0046 | [+0.0023, +0.0069] | ahead |
| gap pls: pqk_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | +0.0084 | [+0.0067, +0.0100] | ahead |
| gap pls: pqk_cv minus rbf_cv | rad-dino | small(4,8,12) | 20 | +0.0037 | [+0.0019, +0.0054] | ahead |
| gap pls: pqk_cv minus rbf_cv | rad-dino | q64 | 20 | +0.0082 | [+0.0052, +0.0113] | ahead |
| gap pls: pqk_cv minus rbf_cv | rad-dino | q128 | 20 | +0.0085 | [+0.0041, +0.0129] | ahead |
| gap pls: fid_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0008 | [-0.0001, +0.0016] | tied |
| gap pls: fid_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | -0.0005 | [-0.0028, +0.0017] | tied |
| gap pls: fid_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | +0.0069 | [+0.0045, +0.0094] | ahead |
| gap pls: fid_cv minus rbf_cv | rad-dino | small(4,8,12) | 20 | +0.0014 | [+0.0004, +0.0023] | tied |
| gap pls: fid_cv minus rbf_cv | rad-dino | q64 | 20 | +0.0040 | [+0.0011, +0.0070] | ahead |
| gap pls: fid_cv minus rbf_cv | rad-dino | q128 | 20 | +0.0052 | [+0.0019, +0.0084] | ahead |
| gap pls: HB_alignf minus C7t_alignf | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0072 | [+0.0048, +0.0096] | ahead |
| gap pls: HB_alignf minus C7t_alignf | medsiglip-448-v2 | q64 | 20 | +0.0098 | [+0.0072, +0.0125] | ahead |
| gap pls: HB_alignf minus C7t_alignf | medsiglip-448-v2 | q128 | 20 | +0.0093 | [+0.0069, +0.0117] | ahead |
| gap pls: HB_alignf minus C7t_alignf | rad-dino | small(4,8,12) | 20 | +0.0044 | [+0.0037, +0.0052] | ahead |
| gap pls: HB_alignf minus C7t_alignf | rad-dino | q64 | 20 | +0.0137 | [+0.0113, +0.0162] | ahead |
| gap pls: HB_alignf minus C7t_alignf | rad-dino | q128 | 20 | +0.0161 | [+0.0133, +0.0189] | ahead |

## variant lda: **quantum gap opens**; quantum benefits more in 0 cells

| contrast | encoder | cell | n | mean | 95% interval | class |
|---|---|---|---|---|---|---|
| D[rbf_cv] lda minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0154 | [-0.0297, -0.0010] | behind |
| D[rbf_cv] lda minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0396 | [-0.0513, -0.0279] | behind |
| D[rbf_cv] lda minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0274 | [-0.0394, -0.0154] | behind |
| D[rbf_cv] lda minus PCA | rad-dino | small(4,8,12) | 20 | +0.0207 | [+0.0042, +0.0373] | ahead |
| D[rbf_cv] lda minus PCA | rad-dino | q64 | 20 | -0.0215 | [-0.0362, -0.0068] | behind |
| D[rbf_cv] lda minus PCA | rad-dino | q128 | 20 | -0.0128 | [-0.0225, -0.0030] | behind |
| D[pqk_cv] lda minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0152 | [-0.0290, -0.0013] | tied |
| D[pqk_cv] lda minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0455 | [-0.0575, -0.0336] | behind |
| D[pqk_cv] lda minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0349 | [-0.0464, -0.0235] | behind |
| D[pqk_cv] lda minus PCA | rad-dino | small(4,8,12) | 20 | +0.0218 | [+0.0047, +0.0388] | ahead |
| D[pqk_cv] lda minus PCA | rad-dino | q64 | 20 | -0.0231 | [-0.0384, -0.0078] | behind |
| D[pqk_cv] lda minus PCA | rad-dino | q128 | 20 | -0.0124 | [-0.0234, -0.0013] | tied |
| D[fid_cv] lda minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0161 | [-0.0302, -0.0019] | behind |
| D[fid_cv] lda minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0461 | [-0.0580, -0.0343] | behind |
| D[fid_cv] lda minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0265 | [-0.0378, -0.0153] | behind |
| D[fid_cv] lda minus PCA | rad-dino | small(4,8,12) | 20 | +0.0200 | [+0.0037, +0.0363] | ahead |
| D[fid_cv] lda minus PCA | rad-dino | q64 | 20 | -0.0232 | [-0.0379, -0.0085] | behind |
| D[fid_cv] lda minus PCA | rad-dino | q128 | 20 | -0.0135 | [-0.0240, -0.0030] | behind |
| D[HB_alignf] lda minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0105 | [-0.0246, +0.0036] | tied |
| D[HB_alignf] lda minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0499 | [-0.0608, -0.0391] | behind |
| D[HB_alignf] lda minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0418 | [-0.0527, -0.0308] | behind |
| D[HB_alignf] lda minus PCA | rad-dino | small(4,8,12) | 20 | +0.0211 | [+0.0045, +0.0377] | ahead |
| D[HB_alignf] lda minus PCA | rad-dino | q64 | 20 | -0.0253 | [-0.0409, -0.0098] | behind |
| D[HB_alignf] lda minus PCA | rad-dino | q128 | 20 | -0.0207 | [-0.0336, -0.0079] | behind |
| D[C7t_alignf] lda minus PCA | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0133 | [-0.0271, +0.0006] | tied |
| D[C7t_alignf] lda minus PCA | medsiglip-448-v2 | q64 | 20 | -0.0445 | [-0.0550, -0.0340] | behind |
| D[C7t_alignf] lda minus PCA | medsiglip-448-v2 | q128 | 20 | -0.0301 | [-0.0401, -0.0201] | behind |
| D[C7t_alignf] lda minus PCA | rad-dino | small(4,8,12) | 20 | +0.0238 | [+0.0074, +0.0402] | ahead |
| D[C7t_alignf] lda minus PCA | rad-dino | q64 | 20 | -0.0248 | [-0.0392, -0.0104] | behind |
| D[C7t_alignf] lda minus PCA | rad-dino | q128 | 20 | -0.0157 | [-0.0263, -0.0051] | behind |
| D[pqk_cv] minus D[rbf_cv] | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0002 | [-0.0037, +0.0041] | tied |
| D[pqk_cv] minus D[rbf_cv] | medsiglip-448-v2 | q64 | 20 | -0.0059 | [-0.0101, -0.0018] | behind |
| D[pqk_cv] minus D[rbf_cv] | medsiglip-448-v2 | q128 | 20 | -0.0075 | [-0.0125, -0.0026] | behind |
| D[pqk_cv] minus D[rbf_cv] | rad-dino | small(4,8,12) | 20 | +0.0010 | [-0.0014, +0.0035] | tied |
| D[pqk_cv] minus D[rbf_cv] | rad-dino | q64 | 20 | -0.0015 | [-0.0051, +0.0020] | tied |
| D[pqk_cv] minus D[rbf_cv] | rad-dino | q128 | 20 | +0.0004 | [-0.0040, +0.0048] | tied |
| D[fid_cv] minus D[rbf_cv] | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0007 | [-0.0024, +0.0010] | tied |
| D[fid_cv] minus D[rbf_cv] | medsiglip-448-v2 | q64 | 20 | -0.0065 | [-0.0094, -0.0036] | behind |
| D[fid_cv] minus D[rbf_cv] | medsiglip-448-v2 | q128 | 20 | +0.0008 | [-0.0034, +0.0051] | tied |
| D[fid_cv] minus D[rbf_cv] | rad-dino | small(4,8,12) | 20 | -0.0007 | [-0.0021, +0.0007] | tied |
| D[fid_cv] minus D[rbf_cv] | rad-dino | q64 | 20 | -0.0017 | [-0.0041, +0.0008] | tied |
| D[fid_cv] minus D[rbf_cv] | rad-dino | q128 | 20 | -0.0007 | [-0.0030, +0.0015] | tied |
| gap lda: pqk_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0032 | [-0.0044, -0.0021] | behind |
| gap lda: pqk_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | -0.0060 | [-0.0088, -0.0033] | behind |
| gap lda: pqk_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | -0.0079 | [-0.0103, -0.0055] | behind |
| gap lda: pqk_cv minus rbf_cv | rad-dino | small(4,8,12) | 20 | -0.0009 | [-0.0017, +0.0000] | tied |
| gap lda: pqk_cv minus rbf_cv | rad-dino | q64 | 20 | -0.0015 | [-0.0041, +0.0012] | tied |
| gap lda: pqk_cv minus rbf_cv | rad-dino | q128 | 20 | +0.0013 | [-0.0020, +0.0046] | tied |
| gap lda: fid_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | 20 | -0.0006 | [-0.0018, +0.0007] | tied |
| gap lda: fid_cv minus rbf_cv | medsiglip-448-v2 | q64 | 20 | -0.0063 | [-0.0083, -0.0043] | behind |
| gap lda: fid_cv minus rbf_cv | medsiglip-448-v2 | q128 | 20 | +0.0008 | [-0.0025, +0.0041] | tied |
| gap lda: fid_cv minus rbf_cv | rad-dino | small(4,8,12) | 20 | -0.0002 | [-0.0010, +0.0005] | tied |
| gap lda: fid_cv minus rbf_cv | rad-dino | q64 | 20 | -0.0026 | [-0.0049, -0.0003] | tied |
| gap lda: fid_cv minus rbf_cv | rad-dino | q128 | 20 | +0.0000 | [-0.0021, +0.0022] | tied |
| gap lda: HB_alignf minus C7t_alignf | medsiglip-448-v2 | small(4,8,12) | 20 | +0.0035 | [+0.0010, +0.0060] | ahead |
| gap lda: HB_alignf minus C7t_alignf | medsiglip-448-v2 | q64 | 20 | -0.0025 | [-0.0071, +0.0020] | tied |
| gap lda: HB_alignf minus C7t_alignf | medsiglip-448-v2 | q128 | 20 | -0.0111 | [-0.0157, -0.0065] | behind |
| gap lda: HB_alignf minus C7t_alignf | rad-dino | small(4,8,12) | 20 | +0.0006 | [-0.0007, +0.0019] | tied |
| gap lda: HB_alignf minus C7t_alignf | rad-dino | q64 | 20 | -0.0005 | [-0.0042, +0.0032] | tied |
| gap lda: HB_alignf minus C7t_alignf | rad-dino | q128 | 20 | -0.0026 | [-0.0065, +0.0013] | tied |

