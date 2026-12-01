# B31a summary: Holm families of the contrast tables (reading of RUNBOOK row B31a applied mechanically)

**Reading: the correction choice is NOT immaterial** (the set of contrasts with adjusted p below 0.05 is not the same under the stored adjustment, AUC-only and the family).
**b_contrasts.csv** (stored adjustment `p_holm`): AUC rows 240, family rows 24; below 0.05: stored 34, AUC-only 34, family 34; status changes 0.

**c1_contrasts.csv** (stored adjustment `p_holm`): AUC rows 126, family rows 18; below 0.05: stored 58, AUC-only 48, family 58; status changes 10.
- fid, 0.03, rad-dino pqk_rule minus rbf_scale: stored 0.0088 (< 0.05), AUC-only 0.0597, family nan
- fid, 0.03, medsiglip-448-v2 pqk_cv minus rbf_cv: stored 0.0243 (< 0.05), AUC-only 0.3334, family nan
- fid, 0.03, medsiglip-448-v2 HB_cv_select minus C7_cv_select: stored 0.0088 (< 0.05), AUC-only 0.0564, family nan
- fid, 0.03, rad-dino HB_cv_select minus C7_cv_select: stored 0.0219 (< 0.05), AUC-only 0.2551, family nan
- fid, 0.03, medsiglip-448-v2 HB_cv_select minus C7t_cv_select: stored 0.0088 (< 0.05), AUC-only 0.0591, family 0.0109
- fid, 0.03, rad-dino HB_cv_select minus C7t_cv_select: stored 0.0178 (< 0.05), AUC-only 0.1807, family 0.0331
- fid, 0.1, medsiglip-448-v2 fid_rule minus rbf_scale: stored 0.0171 (< 0.05), AUC-only 0.0534, family nan
- fid, 0.1, medsiglip-448-v2 fid_cv minus rbf_cv: stored 0.0481 (< 0.05), AUC-only 0.1526, family nan
- pqk, 0.03, medsiglip-448-v2 fid_rule minus rbf_scale: stored 0.0218 (< 0.05), AUC-only 0.0896, family nan
- pqk, 0.03, medsiglip-448-v2 pqk_cv minus rbf_cv: stored 0.0336 (< 0.05), AUC-only 0.1728, family nan

**c2_contrasts.csv** (stored adjustment `p_holm_all`): AUC rows 80, family rows 30; below 0.05: stored 3, AUC-only 6, family 3; status changes 3.
- 200, rad-dino fid_rule minus rbf_cv: stored 0.0644 (>= 0.05), AUC-only 0.0316, family nan
- 283, medsiglip-448-v2 fid_rule minus rbf_cv: stored 0.0878 (>= 0.05), AUC-only 0.0428, family nan
- 600, medsiglip-448-v2 fid_rule minus rbf_cv: stored 0.0863 (>= 0.05), AUC-only 0.0423, family nan

**c3_contrasts.csv** (stored adjustment `p_holm_all`): AUC rows 108, family rows 36; below 0.05: stored 9, AUC-only 9, family 10; status changes 1.
- Lung Opacity, rad-dino HB_alignf minus C7t_alignf: stored 0.2723 (>= 0.05), AUC-only 0.1376, family 0.0491

