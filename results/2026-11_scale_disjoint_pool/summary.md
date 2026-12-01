# Scale on 18 patient-disjoint pool subsets: full summary (COMPLETE, PARTLY, post hoc)

1188 of 1188 unit CSVs in `parts/`, 3 encoders, 18 disjoint subsets (`SHUFFLE_SEED = 20261125`, 0 pairwise patient overlap).

## C1. Concentration shares at `beta = 1` (`full_18`, `half_a`, `half_b`)

| reading | arm | encoder | q=20 | q=24 | q=28 | q=32 | q=48 | q=64 | q=96 | q=128 | q=256 | q=512 | q=full | bracket | subsets per bracket |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_18 | train_only | medsiglip-448 | 0.027 | 0.041 | 0.063 | 0.098 | 0.391 | 0.701 | 0.955 | 0.996 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 18 |
| full_18 | train_only | rad-dino | 0.007 | 0.010 | 0.015 | 0.025 | 0.190 | 0.573 | 0.974 | 0.999 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 13; 64-96: 5 |
| full_18 | train_only | vit-patch32-cls | 0.008 | 0.012 | 0.018 | 0.027 | 0.111 | 0.267 | 0.673 | 0.907 | 1.000 | 1.000 | 1.000 | (64, 96] | 64-96: 17; 96-128: 1 |
| full_18 | transductive | medsiglip-448 | 0.026 | 0.039 | 0.059 | 0.092 | 0.369 | 0.681 | 0.949 | 0.995 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 18 |
| full_18 | transductive | rad-dino | 0.007 | 0.010 | 0.015 | 0.024 | 0.183 | 0.564 | 0.973 | 0.999 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 13; 64-96: 5 |
| full_18 | transductive | vit-patch32-cls | 0.008 | 0.012 | 0.017 | 0.025 | 0.103 | 0.252 | 0.654 | 0.896 | 1.000 | 1.000 | 1.000 | (64, 96] | 64-96: 17; 96-128: 1 |
| half_a | train_only | medsiglip-448 | 0.029 | 0.043 | 0.067 | 0.104 | 0.396 | 0.701 | 0.956 | 0.996 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 9 |
| half_a | train_only | rad-dino | 0.008 | 0.011 | 0.018 | 0.031 | 0.214 | 0.600 | 0.975 | 0.999 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 7; 64-96: 2 |
| half_a | train_only | vit-patch32-cls | 0.008 | 0.013 | 0.018 | 0.027 | 0.114 | 0.280 | 0.689 | 0.915 | 1.000 | 1.000 | 1.000 | (64, 96] | 64-96: 8; 96-128: 1 |
| half_a | transductive | medsiglip-448 | 0.028 | 0.042 | 0.064 | 0.098 | 0.375 | 0.681 | 0.950 | 0.995 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 9 |
| half_a | transductive | rad-dino | 0.007 | 0.011 | 0.017 | 0.029 | 0.208 | 0.592 | 0.974 | 0.999 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 7; 64-96: 2 |
| half_a | transductive | vit-patch32-cls | 0.008 | 0.012 | 0.017 | 0.025 | 0.106 | 0.261 | 0.668 | 0.904 | 1.000 | 1.000 | 1.000 | (64, 96] | 64-96: 8; 96-128: 1 |
| half_b | train_only | medsiglip-448 | 0.024 | 0.038 | 0.058 | 0.092 | 0.385 | 0.701 | 0.954 | 0.996 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 9 |
| half_b | train_only | rad-dino | 0.006 | 0.008 | 0.013 | 0.020 | 0.166 | 0.547 | 0.973 | 0.999 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 6; 64-96: 3 |
| half_b | train_only | vit-patch32-cls | 0.008 | 0.012 | 0.018 | 0.027 | 0.107 | 0.255 | 0.657 | 0.898 | 1.000 | 1.000 | 1.000 | (64, 96] | 64-96: 9 |
| half_b | transductive | medsiglip-448 | 0.024 | 0.036 | 0.055 | 0.086 | 0.364 | 0.681 | 0.948 | 0.995 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 9 |
| half_b | transductive | rad-dino | 0.006 | 0.008 | 0.012 | 0.019 | 0.159 | 0.536 | 0.971 | 0.999 | 1.000 | 1.000 | 1.000 | (48, 64] | 48-64: 6; 64-96: 3 |
| half_b | transductive | vit-patch32-cls | 0.008 | 0.011 | 0.016 | 0.024 | 0.100 | 0.242 | 0.640 | 0.889 | 1.000 | 1.000 | 1.000 | (64, 96] | 64-96: 9 |

## Verdict counts across readings (primary arm `train_only`)

| reading | contrast | metric | slice | PARITY | LOWER | HIGHER | NOT SHOWN | lower_or_failed | neg_mean | min diff (cell) | max diff (cell) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full_18_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 21 | 8 | 0 | 4 | 8 | 32/33 | -0.037 (medsiglip-448:512) | +0.002 (medsiglip-448:full) |
| full_18_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 15 | 6 | 0 | 1 | 6 | 21/22 | -0.037 (medsiglip-448:512) | +0.002 (medsiglip-448:full) |
| full_18_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 27/33 | -0.020 (vit-patch32-cls:512) | +0.004 (rad-dino:128) |
| full_18_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 16/22 | -0.009 (medsiglip-448:48) | +0.004 (rad-dino:128) |
| full_18_stored_rule | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 3 | 28 | 0 | 2 | 28 | 32/33 | -0.367 (rad-dino:96) | +0.000 (medsiglip-448:20) |
| full_18_stored_rule | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 3 | 18 | 0 | 1 | 18 | 21/22 | -0.367 (rad-dino:96) | +0.000 (medsiglip-448:20) |
| full_18_stored_rule | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 11 | 22 | 0 | 0 | 22 | 33/33 | -0.246 (medsiglip-448:full) | -0.007 (rad-dino:20) |
| full_18_stored_rule | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 8 | 14 | 0 | 0 | 14 | 22/22 | -0.246 (medsiglip-448:full) | -0.007 (rad-dino:20) |
| full_18_stored_rule | S3_Qsel_minus_RBFwide | f1 | all_completed | 27 | 5 | 0 | 1 | 5 | 20/33 | -0.051 (medsiglip-448:512) | +0.007 (rad-dino:48) |
| full_18_stored_rule | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 18 | 3 | 0 | 1 | 3 | 13/22 | -0.051 (medsiglip-448:512) | +0.007 (rad-dino:48) |
| full_18_stored_rule | S3_Qsel_minus_RBFwide | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 12/33 | -0.019 (vit-patch32-cls:512) | +0.006 (rad-dino:512) |
| full_18_stored_rule | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 7/22 | -0.005 (medsiglip-448:512) | +0.006 (rad-dino:512) |
| full_18_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 21 | 8 | 0 | 4 | 8 | 32/33 | -0.037 (medsiglip-448:512) | +0.002 (medsiglip-448:full) |
| full_18_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 15 | 6 | 0 | 1 | 6 | 21/22 | -0.037 (medsiglip-448:512) | +0.002 (medsiglip-448:full) |
| full_18_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 32 | 1 | 0 | 0 | 1 | 27/33 | -0.020 (vit-patch32-cls:512) | +0.004 (rad-dino:128) |
| full_18_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 16/22 | -0.009 (medsiglip-448:48) | +0.004 (rad-dino:128) |
| full_18_signflip_rule | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 3 | 28 | 0 | 2 | 28 | 32/33 | -0.367 (rad-dino:96) | +0.000 (medsiglip-448:20) |
| full_18_signflip_rule | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 3 | 18 | 0 | 1 | 18 | 21/22 | -0.367 (rad-dino:96) | +0.000 (medsiglip-448:20) |
| full_18_signflip_rule | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 11 | 21 | 0 | 1 | 21 | 33/33 | -0.246 (medsiglip-448:full) | -0.007 (rad-dino:20) |
| full_18_signflip_rule | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 8 | 13 | 0 | 1 | 13 | 22/22 | -0.246 (medsiglip-448:full) | -0.007 (rad-dino:20) |
| full_18_signflip_rule | S3_Qsel_minus_RBFwide | f1 | all_completed | 27 | 5 | 0 | 1 | 5 | 20/33 | -0.051 (medsiglip-448:512) | +0.007 (rad-dino:48) |
| full_18_signflip_rule | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 18 | 3 | 0 | 1 | 3 | 13/22 | -0.051 (medsiglip-448:512) | +0.007 (rad-dino:48) |
| full_18_signflip_rule | S3_Qsel_minus_RBFwide | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 12/33 | -0.019 (vit-patch32-cls:512) | +0.006 (rad-dino:512) |
| full_18_signflip_rule | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 7/22 | -0.005 (medsiglip-448:512) | +0.006 (rad-dino:512) |
| half_a_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 8 | 6 | 0 | 19 | 6 | 29/33 | -0.040 (medsiglip-448:256) | +0.010 (rad-dino:20) |
| half_a_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 6 | 4 | 0 | 12 | 4 | 18/22 | -0.040 (medsiglip-448:256) | +0.010 (rad-dino:20) |
| half_a_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 33 | 0 | 0 | 0 | 0 | 28/33 | -0.015 (vit-patch32-cls:512) | +0.005 (rad-dino:512) |
| half_a_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 17/22 | -0.011 (medsiglip-448:24) | +0.005 (rad-dino:512) |
| half_a_stored_rule | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 1 | 22 | 0 | 10 | 22 | 31/33 | -0.462 (rad-dino:96) | +0.008 (medsiglip-448:20) |
| half_a_stored_rule | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 1 | 15 | 0 | 6 | 15 | 20/22 | -0.462 (rad-dino:96) | +0.008 (medsiglip-448:20) |
| half_a_stored_rule | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 7 | 22 | 0 | 4 | 24 | 33/33 | -0.232 (medsiglip-448:full) | -0.007 (medsiglip-448:20) |
| half_a_stored_rule | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 5 | 13 | 0 | 4 | 15 | 22/22 | -0.232 (medsiglip-448:full) | -0.007 (medsiglip-448:20) |
| half_a_stored_rule | S3_Qsel_minus_RBFwide | f1 | all_completed | 24 | 3 | 0 | 6 | 3 | 17/33 | -0.049 (medsiglip-448:512) | +0.013 (medsiglip-448:20) |
| half_a_stored_rule | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 16 | 2 | 0 | 4 | 2 | 10/22 | -0.049 (medsiglip-448:512) | +0.013 (medsiglip-448:20) |
| half_a_stored_rule | S3_Qsel_minus_RBFwide | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 14/33 | -0.015 (vit-patch32-cls:512) | +0.006 (rad-dino:512) |
| half_a_stored_rule | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 8/22 | -0.003 (medsiglip-448:64) | +0.006 (rad-dino:512) |
| half_a_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 8 | 3 | 0 | 22 | 3 | 29/33 | -0.040 (medsiglip-448:256) | +0.010 (rad-dino:20) |
| half_a_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 6 | 1 | 0 | 15 | 1 | 18/22 | -0.040 (medsiglip-448:256) | +0.010 (rad-dino:20) |
| half_a_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 33 | 0 | 0 | 0 | 0 | 28/33 | -0.015 (vit-patch32-cls:512) | +0.005 (rad-dino:512) |
| half_a_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 17/22 | -0.011 (medsiglip-448:24) | +0.005 (rad-dino:512) |
| half_a_signflip_rule | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 1 | 22 | 0 | 10 | 23 | 31/33 | -0.462 (rad-dino:96) | +0.008 (medsiglip-448:20) |
| half_a_signflip_rule | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 1 | 15 | 0 | 6 | 15 | 20/22 | -0.462 (rad-dino:96) | +0.008 (medsiglip-448:20) |
| half_a_signflip_rule | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 6 | 21 | 0 | 6 | 23 | 33/33 | -0.232 (medsiglip-448:full) | -0.007 (medsiglip-448:20) |
| half_a_signflip_rule | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 5 | 11 | 0 | 6 | 13 | 22/22 | -0.232 (medsiglip-448:full) | -0.007 (medsiglip-448:20) |
| half_a_signflip_rule | S3_Qsel_minus_RBFwide | f1 | all_completed | 23 | 2 | 0 | 8 | 2 | 17/33 | -0.049 (medsiglip-448:512) | +0.013 (medsiglip-448:20) |
| half_a_signflip_rule | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 15 | 2 | 0 | 5 | 2 | 10/22 | -0.049 (medsiglip-448:512) | +0.013 (medsiglip-448:20) |
| half_a_signflip_rule | S3_Qsel_minus_RBFwide | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 14/33 | -0.015 (vit-patch32-cls:512) | +0.006 (rad-dino:512) |
| half_a_signflip_rule | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 8/22 | -0.003 (medsiglip-448:64) | +0.006 (rad-dino:512) |
| half_b_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 19 | 2 | 0 | 12 | 2 | 30/33 | -0.037 (vit-patch32-cls:512) | +0.004 (vit-patch32-cls:128) |
| half_b_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 14 | 1 | 0 | 7 | 1 | 21/22 | -0.036 (rad-dino:512) | +0.004 (medsiglip-448:full) |
| half_b_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 26/33 | -0.026 (vit-patch32-cls:512) | +0.005 (rad-dino:96) |
| half_b_stored_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 16/22 | -0.010 (medsiglip-448:48) | +0.005 (rad-dino:96) |
| half_b_stored_rule | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 1 | 3 | 0 | 29 | 19 | 33/33 | -0.271 (rad-dino:96) | -0.001 (rad-dino:28) |
| half_b_stored_rule | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 1 | 2 | 0 | 19 | 13 | 22/22 | -0.271 (rad-dino:96) | -0.001 (rad-dino:28) |
| half_b_stored_rule | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 4 | 20 | 0 | 9 | 23 | 33/33 | -0.261 (medsiglip-448:full) | -0.006 (rad-dino:20) |
| half_b_stored_rule | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 2 | 13 | 0 | 7 | 16 | 22/22 | -0.261 (medsiglip-448:full) | -0.006 (rad-dino:20) |
| half_b_stored_rule | S3_Qsel_minus_RBFwide | f1 | all_completed | 25 | 3 | 0 | 5 | 3 | 20/33 | -0.054 (medsiglip-448:512) | +0.006 (medsiglip-448:32) |
| half_b_stored_rule | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 16 | 2 | 0 | 4 | 2 | 15/22 | -0.054 (medsiglip-448:512) | +0.006 (medsiglip-448:32) |
| half_b_stored_rule | S3_Qsel_minus_RBFwide | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 16/33 | -0.022 (vit-patch32-cls:512) | +0.007 (medsiglip-448:24) |
| half_b_stored_rule | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 10/22 | -0.008 (medsiglip-448:512) | +0.007 (medsiglip-448:24) |
| half_b_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 18 | 1 | 0 | 14 | 1 | 30/33 | -0.037 (vit-patch32-cls:512) | +0.004 (vit-patch32-cls:128) |
| half_b_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 14 | 1 | 0 | 7 | 1 | 21/22 | -0.036 (rad-dino:512) | +0.004 (medsiglip-448:full) |
| half_b_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 26/33 | -0.026 (vit-patch32-cls:512) | +0.005 (rad-dino:96) |
| half_b_signflip_rule | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 16/22 | -0.010 (medsiglip-448:48) | +0.005 (rad-dino:96) |
| half_b_signflip_rule | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 0 | 21 | 0 | 12 | 22 | 33/33 | -0.271 (rad-dino:96) | -0.001 (rad-dino:28) |
| half_b_signflip_rule | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 0 | 17 | 0 | 5 | 17 | 22/22 | -0.271 (rad-dino:96) | -0.001 (rad-dino:28) |
| half_b_signflip_rule | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 3 | 13 | 0 | 17 | 18 | 33/33 | -0.261 (medsiglip-448:full) | -0.006 (rad-dino:20) |
| half_b_signflip_rule | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 2 | 10 | 0 | 10 | 13 | 22/22 | -0.261 (medsiglip-448:full) | -0.006 (rad-dino:20) |
| half_b_signflip_rule | S3_Qsel_minus_RBFwide | f1 | all_completed | 24 | 2 | 0 | 7 | 2 | 20/33 | -0.054 (medsiglip-448:512) | +0.006 (medsiglip-448:32) |
| half_b_signflip_rule | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 16 | 2 | 0 | 4 | 2 | 15/22 | -0.054 (medsiglip-448:512) | +0.006 (medsiglip-448:32) |
| half_b_signflip_rule | S3_Qsel_minus_RBFwide | auc | all_completed | 32 | 0 | 0 | 1 | 0 | 16/33 | -0.022 (vit-patch32-cls:512) | +0.007 (medsiglip-448:24) |
| half_b_signflip_rule | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 22 | 0 | 0 | 0 | 0 | 10/22 | -0.008 (medsiglip-448:512) | +0.007 (medsiglip-448:24) |
| stored_s0_9 | C2_primary_Qcv_rule_minus_RBFcv | f1 | all_completed | 12 | 4 | 0 | 17 | 4 | 31/33 | -0.125 (rad-dino:512) | +0.003 (rad-dino:20) |
| stored_s0_9 | C2_primary_Qcv_rule_minus_RBFcv | f1 | two_enc_ms_rd | 9 | 4 | 0 | 9 | 4 | 20/22 | -0.125 (rad-dino:512) | +0.003 (rad-dino:20) |
| stored_s0_9 | C2_primary_Qcv_rule_minus_RBFcv | auc | all_completed | 30 | 0 | 0 | 3 | 0 | 24/33 | -0.036 (vit-patch32-cls:512) | +0.007 (rad-dino:48) |
| stored_s0_9 | C2_primary_Qcv_rule_minus_RBFcv | auc | two_enc_ms_rd | 20 | 0 | 0 | 2 | 0 | 14/22 | -0.016 (medsiglip-448:20) | +0.007 (rad-dino:48) |
| stored_s0_9 | C3_Qcv_beta1_minus_RBFcv | f1 | all_completed | 1 | 21 | 0 | 11 | 24 | 32/33 | -0.361 (rad-dino:64) | +0.001 (rad-dino:20) |
| stored_s0_9 | C3_Qcv_beta1_minus_RBFcv | f1 | two_enc_ms_rd | 1 | 14 | 0 | 7 | 16 | 21/22 | -0.361 (rad-dino:64) | +0.001 (rad-dino:20) |
| stored_s0_9 | C3_Qcv_beta1_minus_RBFcv | auc | all_completed | 5 | 27 | 0 | 1 | 27 | 33/33 | -0.250 (rad-dino:full) | -0.002 (rad-dino:28) |
| stored_s0_9 | C3_Qcv_beta1_minus_RBFcv | auc | two_enc_ms_rd | 5 | 17 | 0 | 0 | 17 | 22/22 | -0.250 (rad-dino:full) | -0.002 (rad-dino:28) |
| stored_s0_9 | S3_Qsel_minus_RBFwide | f1 | all_completed | 22 | 1 | 0 | 10 | 1 | 25/33 | -0.106 (vit-patch32-cls:512) | +0.007 (rad-dino:20) |
| stored_s0_9 | S3_Qsel_minus_RBFwide | f1 | two_enc_ms_rd | 16 | 1 | 0 | 5 | 1 | 16/22 | -0.092 (rad-dino:512) | +0.007 (rad-dino:20) |
| stored_s0_9 | S3_Qsel_minus_RBFwide | auc | all_completed | 31 | 0 | 0 | 2 | 0 | 23/33 | -0.047 (vit-patch32-cls:512) | +0.006 (rad-dino:128) |
| stored_s0_9 | S3_Qsel_minus_RBFwide | auc | two_enc_ms_rd | 21 | 0 | 0 | 1 | 0 | 14/22 | -0.018 (rad-dino:512) | +0.006 (rad-dino:128) |

## Cell-by-cell comparison (`train_only`, C2 primary F1)

| encoder | q | full_18 diff | full_18 stored | full_18 signflip | half_a (k=0..8) | half_b (k=9..17) | half_a vs half_b | stored s0-9 | full_18 vs s0-9 |
|---|---|---|---|---|---|---|---|---|---|
| medsiglip-448 | 20 | -0.002 | PARITY | PARITY | NOT SHOWN (-0.002) | PARITY (-0.002) | not repeated | NOT SHOWN | not repeated |
| medsiglip-448 | 24 | -0.008 | PARITY | PARITY | NOT SHOWN (-0.014) | NOT SHOWN (-0.002) | repeated | QUANTUM LOWER | contradicted |
| medsiglip-448 | 28 | -0.010 | PARITY | PARITY | NOT SHOWN (-0.013) | PARITY (-0.007) | not repeated | QUANTUM LOWER | contradicted |
| medsiglip-448 | 32 | -0.010 | PARITY | PARITY | PARITY (-0.009) | NOT SHOWN (-0.010) | not repeated | QUANTUM LOWER | contradicted |
| medsiglip-448 | 48 | -0.022 | QUANTUM LOWER | QUANTUM LOWER | QUANTUM LOWER (-0.029) | NOT SHOWN (-0.015) | not repeated | QUANTUM LOWER | repeated |
| medsiglip-448 | 64 | -0.019 | QUANTUM LOWER | QUANTUM LOWER | NOT SHOWN (-0.020) | NOT SHOWN (-0.018) | repeated | NOT SHOWN | not repeated |
| medsiglip-448 | 96 | -0.019 | QUANTUM LOWER | QUANTUM LOWER | NOT SHOWN (-0.024) | NOT SHOWN (-0.015) | repeated | NOT SHOWN | not repeated |
| medsiglip-448 | 128 | -0.017 | NOT SHOWN | NOT SHOWN | NOT SHOWN (-0.029) | PARITY (-0.005) | not repeated | NOT SHOWN | repeated |
| medsiglip-448 | 256 | -0.025 | QUANTUM LOWER | QUANTUM LOWER | QUANTUM LOWER (-0.040) | NOT SHOWN (-0.009) | not repeated | NOT SHOWN | not repeated |
| medsiglip-448 | 512 | -0.037 | QUANTUM LOWER | QUANTUM LOWER | QUANTUM LOWER (-0.039) | NOT SHOWN (-0.036) | not repeated | NOT SHOWN | not repeated |
| medsiglip-448 | full | +0.002 | PARITY | PARITY | PARITY (+0.001) | PARITY (+0.004) | repeated | PARITY | repeated |
| rad-dino | 20 | -0.001 | PARITY | PARITY | PARITY (+0.010) | PARITY (-0.011) | repeated | PARITY | repeated |
| rad-dino | 24 | -0.007 | PARITY | PARITY | PARITY (-0.003) | PARITY (-0.011) | repeated | PARITY | repeated |
| rad-dino | 28 | -0.007 | PARITY | PARITY | NOT SHOWN (-0.012) | PARITY (-0.001) | not repeated | PARITY | repeated |
| rad-dino | 32 | -0.001 | PARITY | PARITY | NOT SHOWN (+0.004) | PARITY (-0.007) | not repeated | PARITY | repeated |
| rad-dino | 48 | -0.009 | PARITY | PARITY | NOT SHOWN (-0.012) | PARITY (-0.006) | not repeated | PARITY | repeated |
| rad-dino | 64 | -0.006 | PARITY | PARITY | PARITY (-0.005) | PARITY (-0.008) | repeated | PARITY | repeated |
| rad-dino | 96 | -0.009 | PARITY | PARITY | NOT SHOWN (-0.008) | PARITY (-0.011) | not repeated | PARITY | repeated |
| rad-dino | 128 | -0.004 | PARITY | PARITY | PARITY (+0.004) | PARITY (-0.012) | repeated | PARITY | repeated |
| rad-dino | 256 | -0.014 | PARITY | PARITY | NOT SHOWN (-0.019) | PARITY (-0.009) | not repeated | NOT SHOWN | not repeated |
| rad-dino | 512 | -0.037 | QUANTUM LOWER | QUANTUM LOWER | QUANTUM LOWER (-0.038) | QUANTUM LOWER (-0.036) | repeated | NOT SHOWN | not repeated |
| rad-dino | full | -0.011 | PARITY | PARITY | NOT SHOWN (-0.019) | PARITY (-0.002) | not repeated | NOT SHOWN | not repeated |
| vit-patch32-cls | 20 | -0.016 | NOT SHOWN | NOT SHOWN | NOT SHOWN (-0.020) | NOT SHOWN (-0.012) | repeated | NOT SHOWN | repeated |
| vit-patch32-cls | 24 | -0.017 | NOT SHOWN | NOT SHOWN | NOT SHOWN (-0.024) | NOT SHOWN (-0.010) | repeated | NOT SHOWN | repeated |
| vit-patch32-cls | 28 | -0.012 | PARITY | PARITY | NOT SHOWN (-0.020) | PARITY (-0.004) | not repeated | NOT SHOWN | not repeated |
| vit-patch32-cls | 32 | -0.020 | QUANTUM LOWER | QUANTUM LOWER | QUANTUM LOWER (-0.027) | NOT SHOWN (-0.012) | not repeated | NOT SHOWN | not repeated |
| vit-patch32-cls | 48 | -0.011 | PARITY | PARITY | NOT SHOWN (-0.013) | PARITY (-0.010) | not repeated | NOT SHOWN | not repeated |
| vit-patch32-cls | 64 | -0.011 | PARITY | PARITY | PARITY (-0.011) | NOT SHOWN (-0.011) | not repeated | NOT SHOWN | not repeated |
| vit-patch32-cls | 96 | -0.005 | PARITY | PARITY | NOT SHOWN (-0.014) | PARITY (+0.003) | not repeated | PARITY | repeated |
| vit-patch32-cls | 128 | -0.012 | PARITY | PARITY | NOT SHOWN (-0.028) | PARITY (+0.004) | not repeated | NOT SHOWN | not repeated |
| vit-patch32-cls | 256 | -0.022 | QUANTUM LOWER | QUANTUM LOWER | QUANTUM LOWER (-0.028) | NOT SHOWN (-0.016) | not repeated | PARITY | contradicted |
| vit-patch32-cls | 512 | -0.020 | NOT SHOWN | NOT SHOWN | NOT SHOWN (-0.002) | QUANTUM LOWER (-0.037) | not repeated | NOT SHOWN | repeated |
| vit-patch32-cls | full | -0.008 | PARITY | PARITY | PARITY (-0.009) | PARITY (-0.008) | repeated | PARITY | repeated |
