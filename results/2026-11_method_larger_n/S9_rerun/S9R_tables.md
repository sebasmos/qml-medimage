# S9R: tables of the full rerun, written by the unchanged S9 aggregation code

Status: **complete** (tasks finished per arm: {'cov': 80, 'echo': 80, 'fair': 2, 'lr': 2, 'covtune': 5}, expected {'cov': 80, 'echo': 80, 'fair': 2, 'lr': 2, 'covtune': 5}; failed claims: none).

Fixed readings are those of `../S9/RUNBOOK_S9.md`; the comparison with the stored S9 and its decision rule are in `RUNBOOK_S9R.md` and `compare_summary.json`. Columns named S7 are the S7 values, as in S9.

### (a) Covertype, frozen interior grids, 20 independent draws, 36,837 rows

| q | draws | gap quantum minus RBF | test-row 90% | two-level 90% | positive draws | SD over draws | edge hits bw (Q/R) | S7 primary gap |
|---|---|---|---|---|---|---|---|---|
| 8 | 20 | -0.0104 | [-0.0125, -0.0084] | [-0.0138, -0.0072] | 0 | 0.0070 | 0.00 / 0.00 | -0.0204 |
| 12 | 20 | -0.0006 | [-0.0020, +0.0007] | [-0.0035, +0.0023] | 9 | 0.0068 | 0.00 / 0.00 | -0.0096 |
| 16 | 20 | +0.0014 | [-0.0002, +0.0028] | [-0.0016, +0.0045] | 10 | 0.0074 | 0.00 / 0.05 | -0.0079 |
| 20 | 20 | +0.0011 | [-0.0003, +0.0025] | [-0.0018, +0.0043] | 11 | 0.0073 | 0.00 / 0.10 | -0.0040 |

Fixed reading: q chosen by inner CV = 20; lower bounds -0.0003 (test rows) and -0.0018 (two-level), threshold +0.005, draws 20: **quantum advantage on Covertype NOT supported**.

Exploratory (not in any reading), tuning on 12,000 instead of 4,000 rows, q = 16, 5 draws: mean gap +0.0001 versus +0.0010 with 4,000 tuning rows (`A_covtune_exploratory.csv` lists the selected bandwidths).

### (b) MIMIC-IV-Echo, patient-grouped inner folds, interior grids (full pool, d* by group-CV AUC)

| label | encoder | d* | quantum AUC | quantum minus RBF [90% patient-cluster] | verdict vs RBF | quantum minus logistic regression | level with LR | bw edge Q/R | S7 gap |
|---|---|---|---|---|---|---|---|---|---|
| gender | vjepa2-vitl | full | 0.9096 | -0.0000 [-0.0002, +0.0001] | equivalent | -0.0029 | yes | 0.00 / 0.00 | -0.0001 |
| gender | vjepa2.1-vitl-mimic-pt-100 | full | 0.9241 | +0.0001 [-0.0000, +0.0002] | equivalent | +0.0083 | yes | 0.00 / 0.00 | +0.0000 |
| ins | vjepa2-vitl | full | 0.6951 | -0.0000 [-0.0002, +0.0002] | equivalent | -0.0027 | yes | 0.00 / 0.00 | +0.0000 |
| ins | vjepa2.1-vitl-mimic-pt-100 | full | 0.7101 | +0.0001 [-0.0000, +0.0003] | equivalent | -0.0034 | yes | 0.00 / 0.00 | +0.0001 |

Bandwidth edge-hit rate over all 80 echo tasks: quantum 0.00, RBF 0.00 (S7: 0.91 and 0.91).

### (c) Full embedding, full pool (36,837 rows), everything tuned at the full N

| encoder | quantum (same protocol) | tuned RBF SVM | LR balanced | LR unweighted | best classical | matches (within 0.005) | quantum minus best classical [90%] | exceeds (lower bound above 0) | S7 quantum (tuned on 4,000) | S5/S7 LR |
|---|---|---|---|---|---|---|---|---|---|---|
| rad-dino | 0.7844 | 0.7844 | 0.7837 | 0.7839 | rbf_svm | yes | -0.0001 [-0.0002, -0.0000] | no | 0.7854 | 0.7837 |
| medsiglip | 0.7810 | 0.7810 | 0.7768 | 0.7768 | rbf_svm | yes | +0.0000 [-0.0000, +0.0000] | no | 0.7810 | 0.7768 |

Edge flags, selected settings and inner-CV AUCs are in `C_fairness.csv`.


