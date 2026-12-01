# D20b summary: re-check of D20 against run-level noise (reading of RUNBOOK row D20b)

Noise floor N: largest absolute change of the 24 HC6 regime cell means between two code-identical runs (scores store against parts_b, 240 runs): 0.0001.

**Reading: the written D20 outcome (material) is unchanged and is annotated: confirmed above rerun noise.**

| arm | contrast | encoder | cell | D20 change | change / N |
|---|---|---|---|---|---|
| first | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | small(4,8,12) | +0.0017 | 28.87 |
| first | HB_cv_select minus bar_cvsel | rad-dino | small(4,8,12) | +0.0023 | 38.21 |
| last | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | small(4,8,12) | +0.0015 | 25.47 |
| last | HB_cv_select minus bar_cvsel | medsiglip-448-v2 | large(64,128,256) | +0.0012 | 20.44 |
| last | pqk_cv minus rbf_cv | medsiglip-448-v2 | small(4,8,12) | +0.0022 | 36.33 |
