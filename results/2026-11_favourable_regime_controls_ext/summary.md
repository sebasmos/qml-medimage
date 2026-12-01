# Summary: extended comparator controls with training-only rescaling (post hoc)

- All 5 stages complete on both designs: **True**
- `s20` (20 original subsets, 200 units/stage) completed stages: `['full_hgb_rt', 'full_mlp_s1', 'pca_mlp_s2', 'pca_mlp_s3', 'pca_mlp_s4']`
- `g18` (18 patient-disjoint groups, 180 units/stage) completed stages: `['full_hgb_rt', 'full_mlp_s1', 'pca_mlp_s2', 'pca_mlp_s3', 'pca_mlp_s4']`

## Unit Completion by Stage

| stage | s20 (of 200) | g18 (of 180) |
|---|---:|---:|
| `full_hgb_rt` | 200/200 | 180/180 |
| `full_mlp_s1` | 200/200 | 180/180 |
| `pca_mlp_s2` | 200/200 | 180/180 |
| `pca_mlp_s3` | 200/200 | 180/180 |
| `pca_mlp_s4` | 200/200 | 180/180 |

## 20 Original Subsets (`s20`, `train_only`, `bsp_r2`, seeds 0 to 19)

| stage | n_cands | outcome | MedSigLIP lead [ratio] | RAD-DINO lead [ratio] | T1 (s0-9, m=12) | T2 (>=0.5) |
|---|---:|---|---|---|---|---|
| `C0_full_hgb` | 15 | **LEAD HOLDS** | +2.35 [0.71] | +1.44 [0.72] | 6/6 | holds |
| `M1_with_full_hgb` | 16 | **LEAD HOLDS** | +2.01 [0.61] | +1.53 [0.76] | 6/6 | holds |
| `M1_with_full_hgb_nocap` | 16 | **LEAD HOLDS** | +1.99 [0.60] | +1.53 [0.76] | 6/6 | holds |
| `M1_full` | 17 | **LEAD HOLDS** | +2.01 [0.61] | +1.53 [0.76] | 6/6 | holds |
| `M1_full_nocap` | 17 | **LEAD HOLDS** | +1.99 [0.60] | +1.53 [0.76] | 6/6 | holds |
| `M2_pca_mlp_s2` | 18 | **LEAD HOLDS** | +2.03 [0.61] | +1.42 [0.71] | 6/6 | holds |
| `M2_pca_mlp_s2_nocap` | 18 | **LEAD HOLDS** | +2.03 [0.61] | +1.42 [0.71] | 6/6 | holds |
| `M3_pca_mlp_s3` | 19 | **LEAD HOLDS** | +2.11 [0.64] | +1.39 [0.69] | 6/6 | holds |
| `M3_pca_mlp_s3_nocap` | 19 | **LEAD HOLDS** | +2.11 [0.64] | +1.39 [0.69] | 6/6 | holds |
| `M4_pca_mlp_s4` | 20 | **LEAD HOLDS** | +2.09 [0.63] | +1.25 [0.62] | 6/6 | holds |
| `M4_pca_mlp_s4_nocap` | 20 | **LEAD HOLDS** | +2.09 [0.63] | +1.25 [0.62] | 6/6 | holds |

## 18 Random Patient-Disjoint Groups (`g18`, `train_only`, `bsp_r2`)

| stage | n_cands | outcome | MedSigLIP lead [ratio] | RAD-DINO lead [ratio] | T1 (18 grp, m=12) | T2 (>=0.5) |
|---|---:|---|---|---|---|---|
| `C0_full_hgb` | 15 | **LEAD HOLDS** | +2.13 [0.64] | +1.59 [0.79] | 6/6 | holds |
| `M1_with_full_hgb` | 16 | **PARTLY** | +1.62 [0.49] | +1.50 [0.74] | 6/6 | fails |
| `M1_with_full_hgb_nocap` | 16 | **PARTLY** | +1.62 [0.49] | +1.50 [0.74] | 6/6 | fails |
| `M1_full` | 17 | **PARTLY** | +1.62 [0.49] | +1.50 [0.74] | 6/6 | fails |
| `M1_full_nocap` | 17 | **PARTLY** | +1.62 [0.49] | +1.50 [0.74] | 6/6 | fails |
| `M2_pca_mlp_s2` | 18 | **LEAD HOLDS** | +1.69 [0.51] | +1.52 [0.76] | 6/6 | holds |
| `M2_pca_mlp_s2_nocap` | 18 | **LEAD HOLDS** | +1.69 [0.51] | +1.52 [0.76] | 6/6 | holds |
| `M3_pca_mlp_s3` | 19 | **LEAD HOLDS** | +1.74 [0.52] | +1.40 [0.69] | 6/6 | holds |
| `M3_pca_mlp_s3_nocap` | 19 | **LEAD HOLDS** | +1.74 [0.52] | +1.40 [0.69] | 6/6 | holds |
| `M4_pca_mlp_s4` | 20 | **LEAD HOLDS** | +1.68 [0.51] | +1.47 [0.73] | 6/6 | holds |
| `M4_pca_mlp_s4_nocap` | 20 | **LEAD HOLDS** | +1.68 [0.51] | +1.47 [0.73] | 6/6 | holds |
