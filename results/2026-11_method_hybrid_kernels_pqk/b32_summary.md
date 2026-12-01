# B32a summary: correlation of the two encoders' per-seed deltas (reading of RUNBOOK row B32a applied mechanically)

Regimes: main q4-12, main q64-256, C3 labels q4-12, B02 labels q64-256. r is the mean over labels of the Pearson correlation over seeds (one label for the main regime), interval by bootstrap of the seeds (2,000 resamples).

| regime | contrast | labels | seeds | r | 90% interval | reading | n_eff encoders |
|---|---|---|---|---|---|---|---|
| main q4-12 | HB_cv_select-bar_cvsel | 1 | 20 | +0.18 | [-0.28, +0.67] | independent | 1.69 |
| main q4-12 | HB_cv_select-C7t_cv_select | 1 | 20 | +0.28 | [-0.10, +0.59] | independent | 1.56 |
| main q4-12 | HB_alignf-C7t_alignf | 1 | 20 | +0.04 | [-0.35, +0.38] | independent | 1.93 |
| main q4-12 | HB_cka_select-C7t_cka_select | 1 | 20 | -0.13 | [-0.46, +0.20] | independent | 2.00 |
| main q4-12 | pqk_cv-rbf_cv | 1 | 20 | -0.25 | [-0.71, +0.20] | independent | 2.00 |
| main q4-12 | fid_cv-rbf_cv | 1 | 20 | +0.31 | [-0.13, +0.63] | inconclusive or negative | 1.53 |
| main q64-256 | HB_cv_select-bar_cvsel | 1 | 20 | +0.06 | [-0.21, +0.32] | independent | 1.88 |
| main q64-256 | HB_cv_select-C7t_cv_select | 1 | 20 | +0.18 | [-0.10, +0.57] | independent | 1.70 |
| main q64-256 | HB_alignf-C7t_alignf | 1 | 20 | +0.06 | [-0.34, +0.48] | independent | 1.89 |
| main q64-256 | HB_cka_select-C7t_cka_select | 1 | 20 | +0.07 | [-0.26, +0.45] | independent | 1.87 |
| main q64-256 | pqk_cv-rbf_cv | 1 | 20 | +0.05 | [-0.38, +0.60] | independent | 1.91 |
| main q64-256 | fid_cv-rbf_cv | 1 | 20 | +0.39 | [-0.02, +0.63] | inconclusive or negative | 1.44 |
| C3 labels q4-12 | HB_cv_select-bar_cvsel | 6 | 20 | -0.14 | [-0.25, -0.02] | inconclusive or negative | 2.00 |
| C3 labels q4-12 | HB_cv_select-C7t_cv_select | 6 | 20 | -0.10 | [-0.23, +0.06] | independent | 2.00 |
| C3 labels q4-12 | HB_alignf-C7t_alignf | 6 | 20 | +0.12 | [-0.03, +0.27] | independent | 1.79 |
| C3 labels q4-12 | HB_cka_select-C7t_cka_select | 6 | 20 | -0.02 | [-0.17, +0.15] | independent | 2.00 |
| C3 labels q4-12 | pqk_cv-rbf_cv | 6 | 20 | +0.01 | [-0.14, +0.16] | independent | 1.99 |
| C3 labels q4-12 | fid_cv-rbf_cv | 6 | 20 | -0.22 | [-0.36, -0.09] | inconclusive or negative | 2.00 |
| B02 labels q64-256 | HB_cv_select-bar_cvsel | 6 | 20 | +0.08 | [-0.08, +0.24] | independent | 1.86 |
| B02 labels q64-256 | HB_cv_select-C7t_cv_select | 6 | 20 | +0.03 | [-0.13, +0.23] | independent | 1.94 |
| B02 labels q64-256 | HB_alignf-C7t_alignf | 6 | 20 | -0.07 | [-0.22, +0.10] | independent | 2.00 |
| B02 labels q64-256 | HB_cka_select-C7t_cka_select | 6 | 20 | -0.11 | [-0.26, +0.05] | independent | 2.00 |
| B02 labels q64-256 | pqk_cv-rbf_cv | 6 | 20 | +0.06 | [-0.12, +0.24] | independent | 1.88 |
| B02 labels q64-256 | fid_cv-rbf_cv | 6 | 20 | -0.08 | [-0.20, +0.09] | independent | 2.00 |
