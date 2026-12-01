## Pipeline check: the recomputed pqk_cv against the stored one

240 runs in common; the pick (angle scale, gamma multiplier) is identical in 236 of 240; largest absolute test-AUC difference 0.00282, mean 0.000039; runs above 1e-3: 1; among the runs with an identical pick: largest 0.00033.

## Share of runs (percent) in which the extended grid changed the pick, and in which the pick sits at the new smallest scale

  regime            model  runs  changed  at_new_edge
  q 4-12 medsiglip-448-v2    60     52.0         27.0
  q 4-12         rad-dino    60     23.0         12.0
q 64-256 medsiglip-448-v2    60     33.0         12.0
q 64-256         rad-dino    60     25.0         13.0

## Contrasts (AUC; per-seed mean over the q cells of the regime; exact sign-flip; Holm over this table)

| regime | a | b | model | n_seeds | mean_delta | lo90 | hi90 | wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| q 4-12 | pqk_cv_ext | pqk_cv_again | medsiglip-448-v2 | 20 | +0.0005 | -0.0003 | +0.0016 | 9 | 0.7496 | 1.0000 |
| q 4-12 | pqk_cv_ext | rbf_cv | medsiglip-448-v2 | 20 | -0.0030 | -0.0055 | -0.0005 | 8 | 0.0658 | 1.0000 |
| q 4-12 | pqk_cv_again | rbf_cv | medsiglip-448-v2 | 20 | -0.0035 | -0.0062 | -0.0008 | 8 | 0.0536 | 1.0000 |
| q 4-12 | pqk_cv_stored | rbf_cv | medsiglip-448-v2 | 20 | -0.0035 | -0.0062 | -0.0008 | 8 | 0.0547 | 1.0000 |
| q 4-12 | pqk_cv_ext | pqk_cv_stored | medsiglip-448-v2 | 20 | +0.0004 | -0.0003 | +0.0016 | 8 | 0.7831 | 1.0000 |
| q 4-12 | pqk_cv_ext | pqk_cv_again | rad-dino | 20 | +0.0003 | +0.0000 | +0.0005 | 7 | 0.0762 | 1.0000 |
| q 4-12 | pqk_cv_ext | rbf_cv | rad-dino | 20 | -0.0017 | -0.0036 | +0.0004 | 7 | 0.1967 | 1.0000 |
| q 4-12 | pqk_cv_again | rbf_cv | rad-dino | 20 | -0.0019 | -0.0039 | +0.0001 | 7 | 0.1491 | 1.0000 |
| q 4-12 | pqk_cv_stored | rbf_cv | rad-dino | 20 | -0.0019 | -0.0039 | +0.0001 | 7 | 0.1491 | 1.0000 |
| q 4-12 | pqk_cv_ext | pqk_cv_stored | rad-dino | 20 | +0.0003 | +0.0000 | +0.0005 | 7 | 0.0762 | 1.0000 |
| q 64-256 | pqk_cv_ext | pqk_cv_again | medsiglip-448-v2 | 20 | -0.0001 | -0.0001 | +0.0000 | 4 | 0.3281 | 1.0000 |
| q 64-256 | pqk_cv_ext | rbf_cv | medsiglip-448-v2 | 20 | +0.0006 | -0.0010 | +0.0022 | 12 | 0.5125 | 1.0000 |
| q 64-256 | pqk_cv_again | rbf_cv | medsiglip-448-v2 | 20 | +0.0007 | -0.0009 | +0.0023 | 12 | 0.4866 | 1.0000 |
| q 64-256 | pqk_cv_stored | rbf_cv | medsiglip-448-v2 | 20 | +0.0007 | -0.0008 | +0.0022 | 12 | 0.4875 | 1.0000 |
| q 64-256 | pqk_cv_ext | pqk_cv_stored | medsiglip-448-v2 | 20 | -0.0000 | -0.0001 | +0.0000 | 6 | 0.4346 | 1.0000 |
| q 64-256 | pqk_cv_ext | pqk_cv_again | rad-dino | 20 | -0.0000 | -0.0001 | +0.0000 | 7 | 0.4429 | 1.0000 |
| q 64-256 | pqk_cv_ext | rbf_cv | rad-dino | 20 | +0.0011 | -0.0011 | +0.0034 | 9 | 0.4527 | 1.0000 |
| q 64-256 | pqk_cv_again | rbf_cv | rad-dino | 20 | +0.0011 | -0.0012 | +0.0034 | 9 | 0.4440 | 1.0000 |
| q 64-256 | pqk_cv_stored | rbf_cv | rad-dino | 20 | +0.0011 | -0.0011 | +0.0034 | 9 | 0.4304 | 1.0000 |
| q 64-256 | pqk_cv_ext | pqk_cv_stored | rad-dino | 20 | -0.0000 | -0.0001 | +0.0000 | 9 | 0.6620 | 1.0000 |

## Decision rule of RUNBOOK.md row E1, applied mechanically

pqk_cv_ext minus rbf_cv by regime and encoder: [-0.003, -0.0017, 0.0006, 0.0011] (largest +0.0011); verdict: **the statements stand; the extended-grid values are quoted next to the original ones**.
