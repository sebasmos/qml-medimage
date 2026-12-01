# Summary: engineered-label lead on 18 patient-disjoint pool subsets (post hoc)

- Tier 2a units: 720 of 720 (`train_only` primary + `transductive` sensitivity, `bsp_r2` + `bsp_b1`).
- Tier 2b units: 180 of 180 (`bsp_r2`, `train_only`, comparator controls `< 500` CPU hours).
- Partition verified identical to `results/2026-11_bands_disjoint_pool/step0_partition_check.json`: 42,837 unique patients, 18 disjoint subsets of 2,370, 0 pairwise overlap across 153 pairs.
- Stored recomputation max abs diff: 2.22e-16; cross-tier alignment max abs diff: 3.06e-14.

## Tier 2a Outcome (primary: `train_only`, `bsp_r2`, 18 disjoint subsets): **LEAD HOLDS**

- T1 (`p_adj_12 < 0.05` and `delta > 0`, 6 contrasts): holds (6 of 6 ahead).
- T2 (ratio to stored `train_only` 20-seed `bestpooled` lead >= 0.50): holds (MedSigLIP-448 v2: +2.83 vs +3.31, ratio 0.85; RAD-DINO: +2.08 vs +2.01, ratio 1.04).

### Tier 2a Contrasts (`train_only`, `q_tuned`, test accuracy, accuracy points)

| map | encoder | comparator | delta [90% boot CI] | wins/18 | p_raw | p_adj_12 | p_holm_2 | reading (m=12) | transductive delta |
|---|---|---|---|---|---|---|---|---|---|
| `bsp_r2` | MedSigLIP-448 v2 | `rbf_tuned` | +3.60 [+3.26, +3.94] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +3.80 |
| `bsp_r2` | MedSigLIP-448 v2 | `lin_tuned` | +25.89 [+24.92, +26.94] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +25.41 |
| `bsp_r2` | MedSigLIP-448 v2 | `bestpooled` | +2.83 [+2.58, +3.08] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +2.89 |
| `bsp_r2` | RAD-DINO | `rbf_tuned` | +2.44 [+2.09, +2.81] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +2.21 |
| `bsp_r2` | RAD-DINO | `lin_tuned` | +25.00 [+23.78, +26.36] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +24.96 |
| `bsp_r2` | RAD-DINO | `bestpooled` | +2.08 [+1.77, +2.42] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +2.02 |
| `bsp_b1` | MedSigLIP-448 v2 | `rbf_tuned` | -0.12 [-0.22, -0.02] | 4/18 | 8.60e-02 | 1.0000 | 0.0860 | not separated | -0.13 |
| `bsp_b1` | MedSigLIP-448 v2 | `lin_tuned` | +1.06 [+0.88, +1.26] | 18/18 | 7.63e-06 | 0.0001 | 0.0000 | ahead | +0.99 |
| `bsp_b1` | MedSigLIP-448 v2 | `bestpooled` | -0.09 [-0.18, +0.01] | 5/18 | 1.80e-01 | 1.0000 | 0.1800 | not separated | -0.13 |
| `bsp_b1` | RAD-DINO | `rbf_tuned` | -0.11 [-0.20, -0.03] | 6/18 | 7.70e-02 | 0.9245 | 0.0770 | not separated | -0.11 |
| `bsp_b1` | RAD-DINO | `lin_tuned` | +0.66 [+0.36, +1.02] | 14/18 | 7.17e-04 | 0.0086 | 0.0007 | ahead | +0.68 |
| `bsp_b1` | RAD-DINO | `bestpooled` | -0.12 [-0.21, -0.04] | 5/18 | 4.08e-02 | 0.4900 | 0.0408 | not separated | -0.12 |

## Tier 2b Comparator Controls (`bsp_r2`, `train_only`, `< 500` CPU hours each)

| stage | outcome | MedSigLIP lead vs best [ratio vs stored] | RAD-DINO lead vs best [ratio vs stored] | T1 (m=12) | T2 (>=0.5) |
|---|---|---|---|---|---|
| `T2a_orig` | **LEAD HOLDS** | +2.83 [0.85] | +2.08 [1.04] | 6/6 | holds |
| `W4_widegrid` | **LEAD HOLDS** | +2.78 [0.84] | +1.91 [0.95] | 6/6 | holds |
| `W5_widegrid2` | **LEAD HOLDS** | +2.78 [0.84] | +1.96 [0.97] | 6/6 | holds |
| `W5_nocap` | **LEAD HOLDS** | +2.78 [0.84] | +1.96 [0.98] | 6/6 | holds |
| `C0_comparators` | **LEAD HOLDS** | +2.13 [0.64] | +1.59 [0.79] | 6/6 | holds |
| `M1_mlp_stage1_pca` | **PARTLY** | +1.62 [0.49] | +1.50 [0.74] | 6/6 | fails |
| `M1_nocap` | **PARTLY** | +1.62 [0.49] | +1.50 [0.74] | 6/6 | fails |

### Controls NOT run (`>= 500` CPU hours estimated from stored logs)

- `full_hgb_rt` (Retuned gradient boosting on full embedding (72 pts)): not run, estimated 604 CPU hours (combined PCA+full 621 CPU hours; picked in 0 of 200 stored units).
- `full_mlp_s1` (Perceptron widening stage 1 on full embedding): not run, estimated 649 CPU hours (combined stage 1 PCA+full 765 CPU hours; picked in 0 of 200 stored units).
- `pca_mlp_s2` (Perceptron widening stage 2 on PCA): not run, estimated 651 CPU hours.
- `pca_mlp_s3` (Perceptron widening stage 3 on PCA): not run, estimated 3,029 CPU hours (3,809 CPU hours from per-fit sum).
- `pca_mlp_s4` (Perceptron widening stage 4 on PCA (comparators_mlp_ext)): not run, estimated 13,037 to 14,174 CPU hours.
