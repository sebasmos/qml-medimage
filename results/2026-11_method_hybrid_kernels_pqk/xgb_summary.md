# XGB1: XGBoost as a classical comparator (issue #60 follow-up)

XGBoost 2.1.4 on the q PCA features (`xgb_pca`, q = 4, 8, 12, 64, 128, 256) and on the whole embedding (`xgb_full`), tuned by 5-fold cross-validated AUC over four configurations (max_depth 2 or 4, 100 or 300 trees, learning rate 0.1), class balance by scale_pos_weight; same splits and folds as B; seeds per encoder: medsiglip-448-v2 20, rad-dino 20. Contrasts are AUC, per-seed mean over the q cells of the regime; Holm over all contrasts of the table.

## Mean test AUC

| regime | model | HB_alignf | bar_cvsel | fid_cv | gb | lr | lr_full | pqk_cv | rbf_cv | rf | xgb_full | xgb_full_wide | xgb_pca | xgb_pca_wide |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q 4-12 | medsiglip-448-v2 | 0.7055 | 0.7137 | 0.7148 | 0.69 | 0.7163 | 0.7601 | 0.7112 | 0.7146 | 0.6768 | 0.7495 | 0.7512 | 0.7015 | 0.7048 |
| q 4-12 | rad-dino | 0.7076 | 0.7094 | 0.7094 | 0.6851 | 0.7105 | 0.754 | 0.7069 | 0.7088 | 0.6777 | 0.7273 | 0.7324 | 0.6951 | 0.6989 |
| q 64-256 | medsiglip-448-v2 | 0.7449 | 0.7437 | 0.7435 | 0.7151 | 0.7366 | 0.7601 | 0.7431 | 0.7424 | 0.7068 | 0.7495 | 0.7512 | 0.721 | 0.7247 |
| q 64-256 | rad-dino | 0.7515 | 0.7483 | 0.7494 | 0.7138 | 0.7409 | 0.754 | 0.7501 | 0.7489 | 0.7155 | 0.7273 | 0.7324 | 0.7174 | 0.7207 |

## Contrasts

| a | b | regime | model | n_seeds | mean_delta | lo90 | hi90 | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| xgb_pca | rbf_cv | q 4-12 | medsiglip-448-v2 | 20 | -0.0131 | -0.0182 | -0.008 | 2 | 0.0004 | 0.0201 |
| xgb_pca | rbf_cv | q 4-12 | rad-dino | 20 | -0.0137 | -0.0187 | -0.009 | 3 | 0.0002 | 0.0143 |
| xgb_pca | rbf_cv | q 64-256 | medsiglip-448-v2 | 20 | -0.0215 | -0.0257 | -0.0169 | 1 | 0.0 | 0.001 |
| xgb_pca | rbf_cv | q 64-256 | rad-dino | 20 | -0.0315 | -0.0376 | -0.0252 | 1 | 0.0 | 0.0006 |
| xgb_pca | gb | q 4-12 | medsiglip-448-v2 | 20 | 0.0116 | 0.007 | 0.016 | 18 | 0.0008 | 0.0362 |
| xgb_pca | gb | q 4-12 | rad-dino | 20 | 0.01 | 0.0069 | 0.013 | 18 | 0.0001 | 0.0053 |
| xgb_pca | gb | q 64-256 | medsiglip-448-v2 | 20 | 0.0058 | -0.0 | 0.0117 | 12 | 0.1289 | 1.0 |
| xgb_pca | gb | q 64-256 | rad-dino | 20 | 0.0037 | -0.0005 | 0.0077 | 13 | 0.1676 | 1.0 |
| xgb_pca | lr | q 4-12 | medsiglip-448-v2 | 20 | -0.0148 | -0.0198 | -0.0095 | 3 | 0.0004 | 0.0199 |
| xgb_pca | lr | q 4-12 | rad-dino | 20 | -0.0154 | -0.0202 | -0.0104 | 2 | 0.0001 | 0.0077 |
| xgb_pca | lr | q 64-256 | medsiglip-448-v2 | 20 | -0.0156 | -0.0211 | -0.01 | 5 | 0.0003 | 0.0183 |
| xgb_pca | lr | q 64-256 | rad-dino | 20 | -0.0234 | -0.0301 | -0.0166 | 2 | 0.0001 | 0.0049 |
| xgb_pca | bar_cvsel | q 4-12 | medsiglip-448-v2 | 20 | -0.0122 | -0.0171 | -0.0072 | 3 | 0.0008 | 0.0372 |
| xgb_pca | bar_cvsel | q 4-12 | rad-dino | 20 | -0.0143 | -0.0188 | -0.0097 | 1 | 0.0 | 0.0033 |
| xgb_pca | bar_cvsel | q 64-256 | medsiglip-448-v2 | 20 | -0.0227 | -0.0271 | -0.018 | 2 | 0.0 | 0.001 |
| xgb_pca | bar_cvsel | q 64-256 | rad-dino | 20 | -0.0309 | -0.0367 | -0.0249 | 1 | 0.0 | 0.0006 |
| fid_cv | xgb_pca | q 4-12 | medsiglip-448-v2 | 20 | 0.0132 | 0.0078 | 0.0186 | 17 | 0.0008 | 0.0366 |
| fid_cv | xgb_pca | q 4-12 | rad-dino | 20 | 0.0142 | 0.0089 | 0.0196 | 17 | 0.0004 | 0.0199 |
| fid_cv | xgb_pca | q 64-256 | medsiglip-448-v2 | 20 | 0.0225 | 0.0173 | 0.0277 | 19 | 0.0 | 0.0008 |
| fid_cv | xgb_pca | q 64-256 | rad-dino | 20 | 0.032 | 0.0257 | 0.0381 | 18 | 0.0 | 0.0007 |
| pqk_cv | xgb_pca | q 4-12 | medsiglip-448-v2 | 20 | 0.0096 | 0.0048 | 0.0143 | 16 | 0.0055 | 0.1682 |
| pqk_cv | xgb_pca | q 4-12 | rad-dino | 20 | 0.0118 | 0.0068 | 0.0168 | 16 | 0.0015 | 0.0618 |
| pqk_cv | xgb_pca | q 64-256 | medsiglip-448-v2 | 20 | 0.0222 | 0.0175 | 0.0268 | 18 | 0.0 | 0.001 |
| pqk_cv | xgb_pca | q 64-256 | rad-dino | 20 | 0.0326 | 0.0255 | 0.0391 | 18 | 0.0 | 0.0007 |
| HB_alignf | xgb_pca | q 4-12 | medsiglip-448-v2 | 20 | 0.0039 | -0.0025 | 0.0103 | 12 | 0.3348 | 1.0 |
| HB_alignf | xgb_pca | q 4-12 | rad-dino | 20 | 0.0125 | 0.0071 | 0.018 | 15 | 0.002 | 0.0757 |
| HB_alignf | xgb_pca | q 64-256 | medsiglip-448-v2 | 20 | 0.0239 | 0.0188 | 0.0291 | 19 | 0.0 | 0.0006 |
| HB_alignf | xgb_pca | q 64-256 | rad-dino | 20 | 0.0341 | 0.0277 | 0.0404 | 18 | 0.0 | 0.0007 |
| xgb_full | lr_full | q 4-12 | medsiglip-448-v2 | 20 | -0.0106 | -0.0152 | -0.006 | 3 | 0.0021 | 0.0769 |
| xgb_full | lr_full | q 4-12 | rad-dino | 20 | -0.0266 | -0.0342 | -0.0191 | 2 | 0.0 | 0.0013 |
| xgb_full | lr_full | q 64-256 | medsiglip-448-v2 | 20 | -0.0106 | -0.0151 | -0.0059 | 3 | 0.0021 | 0.0769 |
| xgb_full | lr_full | q 64-256 | rad-dino | 20 | -0.0266 | -0.0341 | -0.0192 | 2 | 0.0 | 0.0013 |
| xgb_full | rbf_cv | q 4-12 | medsiglip-448-v2 | 20 | 0.0348 | 0.0279 | 0.0416 | 19 | 0.0 | 0.0006 |
| xgb_full | rbf_cv | q 4-12 | rad-dino | 20 | 0.0185 | 0.0065 | 0.0305 | 13 | 0.024 | 0.5535 |
| xgb_full | rbf_cv | q 64-256 | medsiglip-448-v2 | 20 | 0.007 | 0.0012 | 0.0131 | 11 | 0.0728 | 1.0 |
| xgb_full | rbf_cv | q 64-256 | rad-dino | 20 | -0.0216 | -0.0292 | -0.0139 | 4 | 0.0003 | 0.0183 |
| xgb_full | bar_cvsel | q 4-12 | medsiglip-448-v2 | 20 | 0.0357 | 0.0286 | 0.0426 | 19 | 0.0 | 0.0006 |
| xgb_full | bar_cvsel | q 4-12 | rad-dino | 20 | 0.0179 | 0.0064 | 0.0294 | 13 | 0.0231 | 0.5535 |
| xgb_full | bar_cvsel | q 64-256 | medsiglip-448-v2 | 20 | 0.0057 | 0.0001 | 0.0115 | 11 | 0.1229 | 1.0 |
| xgb_full | bar_cvsel | q 64-256 | rad-dino | 20 | -0.021 | -0.0287 | -0.0133 | 4 | 0.0003 | 0.0187 |
| fid_cv | xgb_full | q 4-12 | medsiglip-448-v2 | 20 | -0.0347 | -0.0413 | -0.0277 | 1 | 0.0 | 0.0004 |
| fid_cv | xgb_full | q 4-12 | rad-dino | 20 | -0.018 | -0.0305 | -0.0062 | 7 | 0.0267 | 0.5881 |
| fid_cv | xgb_full | q 64-256 | medsiglip-448-v2 | 20 | -0.006 | -0.0117 | -0.0004 | 9 | 0.1109 | 1.0 |
| fid_cv | xgb_full | q 64-256 | rad-dino | 20 | 0.0221 | 0.014 | 0.0298 | 17 | 0.0003 | 0.0181 |
| pqk_cv | xgb_full | q 4-12 | medsiglip-448-v2 | 20 | -0.0383 | -0.0448 | -0.0312 | 1 | 0.0 | 0.0004 |
| pqk_cv | xgb_full | q 4-12 | rad-dino | 20 | -0.0204 | -0.0332 | -0.0082 | 7 | 0.0172 | 0.4474 |
| pqk_cv | xgb_full | q 64-256 | medsiglip-448-v2 | 20 | -0.0063 | -0.012 | -0.0007 | 9 | 0.0863 | 1.0 |
| pqk_cv | xgb_full | q 64-256 | rad-dino | 20 | 0.0227 | 0.0147 | 0.0309 | 17 | 0.0004 | 0.0192 |
| xgb_pca_wide | rbf_cv | q 4-12 | medsiglip-448-v2 | 20 | -0.0098 | -0.0145 | -0.005 | 5 | 0.0037 | 0.1254 |
| xgb_pca_wide | rbf_cv | q 4-12 | rad-dino | 20 | -0.0099 | -0.0145 | -0.0056 | 3 | 0.0007 | 0.0316 |
| xgb_pca_wide | rbf_cv | q 64-256 | medsiglip-448-v2 | 20 | -0.0177 | -0.0223 | -0.0129 | 3 | 0.0 | 0.0028 |
| xgb_pca_wide | rbf_cv | q 64-256 | rad-dino | 20 | -0.0283 | -0.0356 | -0.0206 | 2 | 0.0 | 0.0033 |
| xgb_pca_wide | gb | q 4-12 | medsiglip-448-v2 | 20 | 0.0148 | 0.0094 | 0.0201 | 17 | 0.0003 | 0.0188 |
| xgb_pca_wide | gb | q 4-12 | rad-dino | 20 | 0.0138 | 0.0101 | 0.0174 | 18 | 0.0 | 0.0031 |
| xgb_pca_wide | gb | q 64-256 | medsiglip-448-v2 | 20 | 0.0096 | 0.0054 | 0.0138 | 16 | 0.0013 | 0.0537 |
| xgb_pca_wide | gb | q 64-256 | rad-dino | 20 | 0.0069 | 0.0019 | 0.0115 | 16 | 0.0341 | 0.6827 |
| xgb_pca_wide | lr | q 4-12 | medsiglip-448-v2 | 20 | -0.0115 | -0.0165 | -0.0065 | 7 | 0.0019 | 0.0725 |
| xgb_pca_wide | lr | q 4-12 | rad-dino | 20 | -0.0115 | -0.0159 | -0.0069 | 5 | 0.0008 | 0.0372 |
| xgb_pca_wide | lr | q 64-256 | medsiglip-448-v2 | 20 | -0.0119 | -0.018 | -0.0061 | 6 | 0.0046 | 0.1511 |
| xgb_pca_wide | lr | q 64-256 | rad-dino | 20 | -0.0202 | -0.0277 | -0.0121 | 3 | 0.0011 | 0.0472 |
| xgb_pca_wide | bar_cvsel | q 4-12 | medsiglip-448-v2 | 20 | -0.0089 | -0.0137 | -0.004 | 7 | 0.0074 | 0.2151 |
| xgb_pca_wide | bar_cvsel | q 4-12 | rad-dino | 20 | -0.0105 | -0.0147 | -0.0065 | 2 | 0.0004 | 0.0199 |
| xgb_pca_wide | bar_cvsel | q 64-256 | medsiglip-448-v2 | 20 | -0.019 | -0.0235 | -0.0142 | 2 | 0.0 | 0.0015 |
| xgb_pca_wide | bar_cvsel | q 64-256 | rad-dino | 20 | -0.0277 | -0.0349 | -0.0202 | 2 | 0.0 | 0.003 |
| fid_cv | xgb_pca_wide | q 4-12 | medsiglip-448-v2 | 20 | 0.0099 | 0.0049 | 0.015 | 15 | 0.0047 | 0.1511 |
| fid_cv | xgb_pca_wide | q 4-12 | rad-dino | 20 | 0.0104 | 0.0059 | 0.0153 | 17 | 0.0013 | 0.0537 |
| fid_cv | xgb_pca_wide | q 64-256 | medsiglip-448-v2 | 20 | 0.0187 | 0.0136 | 0.0236 | 17 | 0.0 | 0.0021 |
| fid_cv | xgb_pca_wide | q 64-256 | rad-dino | 20 | 0.0287 | 0.0211 | 0.0359 | 18 | 0.0 | 0.003 |
| pqk_cv | xgb_pca_wide | q 4-12 | medsiglip-448-v2 | 20 | 0.0064 | 0.0025 | 0.0104 | 15 | 0.0181 | 0.4519 |
| pqk_cv | xgb_pca_wide | q 4-12 | rad-dino | 20 | 0.008 | 0.0042 | 0.0119 | 17 | 0.0031 | 0.1094 |
| pqk_cv | xgb_pca_wide | q 64-256 | medsiglip-448-v2 | 20 | 0.0184 | 0.0137 | 0.0231 | 19 | 0.0 | 0.0011 |
| pqk_cv | xgb_pca_wide | q 64-256 | rad-dino | 20 | 0.0294 | 0.0214 | 0.037 | 18 | 0.0001 | 0.0039 |
| HB_alignf | xgb_pca_wide | q 4-12 | medsiglip-448-v2 | 20 | 0.0007 | -0.0054 | 0.0062 | 11 | 0.8601 | 1.0 |
| HB_alignf | xgb_pca_wide | q 4-12 | rad-dino | 20 | 0.0086 | 0.0041 | 0.0133 | 15 | 0.0054 | 0.1682 |
| HB_alignf | xgb_pca_wide | q 64-256 | medsiglip-448-v2 | 20 | 0.0201 | 0.0153 | 0.0253 | 19 | 0.0 | 0.0006 |
| HB_alignf | xgb_pca_wide | q 64-256 | rad-dino | 20 | 0.0309 | 0.0231 | 0.0382 | 18 | 0.0 | 0.0018 |
| xgb_full_wide | lr_full | q 4-12 | medsiglip-448-v2 | 20 | -0.0089 | -0.0137 | -0.0041 | 4 | 0.0084 | 0.2365 |
| xgb_full_wide | lr_full | q 4-12 | rad-dino | 20 | -0.0215 | -0.0271 | -0.0162 | 1 | 0.0 | 0.0007 |
| xgb_full_wide | lr_full | q 64-256 | medsiglip-448-v2 | 20 | -0.0089 | -0.0139 | -0.0042 | 4 | 0.0084 | 0.2365 |
| xgb_full_wide | lr_full | q 64-256 | rad-dino | 20 | -0.0215 | -0.0269 | -0.0159 | 1 | 0.0 | 0.0007 |
| xgb_full_wide | rbf_cv | q 4-12 | medsiglip-448-v2 | 20 | 0.0365 | 0.0296 | 0.0433 | 20 | 0.0 | 0.0002 |
| xgb_full_wide | rbf_cv | q 4-12 | rad-dino | 20 | 0.0236 | 0.0147 | 0.0326 | 17 | 0.0003 | 0.0173 |
| xgb_full_wide | rbf_cv | q 64-256 | medsiglip-448-v2 | 20 | 0.0087 | 0.0018 | 0.0158 | 13 | 0.0592 | 1.0 |
| xgb_full_wide | rbf_cv | q 64-256 | rad-dino | 20 | -0.0165 | -0.0224 | -0.0106 | 5 | 0.0002 | 0.0136 |
| xgb_full_wide | bar_cvsel | q 4-12 | medsiglip-448-v2 | 20 | 0.0374 | 0.0307 | 0.0445 | 20 | 0.0 | 0.0002 |
| xgb_full_wide | bar_cvsel | q 4-12 | rad-dino | 20 | 0.023 | 0.0149 | 0.0311 | 18 | 0.0002 | 0.0132 |
| xgb_full_wide | bar_cvsel | q 64-256 | medsiglip-448-v2 | 20 | 0.0075 | 0.0012 | 0.0137 | 14 | 0.0772 | 1.0 |
| xgb_full_wide | bar_cvsel | q 64-256 | rad-dino | 20 | -0.0159 | -0.0217 | -0.0104 | 3 | 0.0002 | 0.011 |
| fid_cv | xgb_full_wide | q 4-12 | medsiglip-448-v2 | 20 | -0.0364 | -0.0436 | -0.0293 | 0 | 0.0 | 0.0002 |
| fid_cv | xgb_full_wide | q 4-12 | rad-dino | 20 | -0.0231 | -0.0322 | -0.0144 | 3 | 0.0003 | 0.0188 |
| fid_cv | xgb_full_wide | q 64-256 | medsiglip-448-v2 | 20 | -0.0077 | -0.0146 | -0.0009 | 6 | 0.0844 | 1.0 |
| fid_cv | xgb_full_wide | q 64-256 | rad-dino | 20 | 0.017 | 0.0111 | 0.023 | 18 | 0.0001 | 0.0081 |
| pqk_cv | xgb_full_wide | q 4-12 | medsiglip-448-v2 | 20 | -0.04 | -0.0467 | -0.0331 | 0 | 0.0 | 0.0002 |
| pqk_cv | xgb_full_wide | q 4-12 | rad-dino | 20 | -0.0255 | -0.0348 | -0.0163 | 5 | 0.0004 | 0.0192 |
| pqk_cv | xgb_full_wide | q 64-256 | medsiglip-448-v2 | 20 | -0.008 | -0.0146 | -0.0016 | 7 | 0.0604 | 1.0 |
| pqk_cv | xgb_full_wide | q 64-256 | rad-dino | 20 | 0.0176 | 0.0119 | 0.0236 | 18 | 0.0 | 0.003 |
| xgb_pca_wide | xgb_pca | q 4-12 | medsiglip-448-v2 | 20 | 0.0033 | 0.0005 | 0.0063 | 13 | 0.0853 | 1.0 |
| xgb_pca_wide | xgb_pca | q 4-12 | rad-dino | 20 | 0.0038 | 0.0012 | 0.0065 | 13 | 0.0325 | 0.6827 |
| xgb_pca_wide | xgb_pca | q 64-256 | medsiglip-448-v2 | 20 | 0.0038 | -0.0004 | 0.0079 | 13 | 0.1666 | 1.0 |
| xgb_pca_wide | xgb_pca | q 64-256 | rad-dino | 20 | 0.0032 | 0.0002 | 0.0062 | 14 | 0.1003 | 1.0 |
| xgb_full_wide | xgb_full | q 4-12 | medsiglip-448-v2 | 20 | 0.0017 | -0.0025 | 0.006 | 11 | 0.5167 | 1.0 |
| xgb_full_wide | xgb_full | q 4-12 | rad-dino | 20 | 0.0051 | 0.0001 | 0.0099 | 13 | 0.1079 | 1.0 |
| xgb_full_wide | xgb_full | q 64-256 | medsiglip-448-v2 | 20 | 0.0017 | -0.0025 | 0.0059 | 11 | 0.5167 | 1.0 |
| xgb_full_wide | xgb_full | q 64-256 | rad-dino | 20 | 0.0051 | 0.0001 | 0.0098 | 13 | 0.1079 | 1.0 |

## Classical bar of B recomputed with xgb_pca among the candidates (selection by cross-validated AUC)

| pass_ | regime | model | runs | share_xgb_picked | new_minus_old_bar | lo90 | hi90 |
|---|---|---|---|---|---|---|---|
| first | q 4-12 | medsiglip-448-v2 | 60 | 0.017 | -0.0 | -0.0001 | 0.0 |
| first | q 4-12 | rad-dino | 60 | 0.05 | 0.0002 | -0.0002 | 0.0008 |
| first | q 64-256 | medsiglip-448-v2 | 60 | 0.017 | -0.0004 | -0.0013 | 0.0 |
| first | q 64-256 | rad-dino | 60 | 0.033 | -0.001 | -0.0028 | 0.0 |
| wide | q 4-12 | medsiglip-448-v2 | 60 | 0.15 | -0.0007 | -0.0014 | 0.0001 |
| wide | q 4-12 | rad-dino | 60 | 0.05 | 0.0003 | -0.0002 | 0.0011 |
| wide | q 64-256 | medsiglip-448-v2 | 60 | 0.117 | -0.0026 | -0.0071 | 0.0006 |
| wide | q 64-256 | rad-dino | 60 | 0.05 | -0.0015 | -0.003 | -0.0005 |

## Where the picks sit in the grids (share of runs at the lowest-capacity configuration of the pass)

| method | runs | share_lowest_capacity | share_min_depth |
|---|---|---|---|
| xgb_pca | 240 | 0.858 | 0.908 |
| xgb_full | 40 | 0.5 | 0.525 |
| xgb_pca_wide | 240 | 0.0 | 0.396 |
| xgb_full_wide | 40 | 0.0 | 0.075 |

## Decision rule of RUNBOOK.md row XGB1, applied mechanically

Verdict: **the classical bar is unchanged: XGBoost is not above the tuned RBF on the kernel features and not above full-embedding logistic regression on the whole embedding in any cell (largest mean difference -0.0089, largest upper end -0.0041)**.
