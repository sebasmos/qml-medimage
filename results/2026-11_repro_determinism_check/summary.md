# 10% Clean-Export Reproduction Check and 5% Double-Run Determinism Summary

- Overall DoD #4 outcome (`LIMIT = 0.0042`): **not reproduced**
- Folders verified: **13** (5792 total units)
- 10% clean-export sample (`REPRO_SAMPLE_SEED = 20261126`): **584** units (584/584 on a distinct Slurm node, 584/584 clean-export provenance OK)
- Family verdicts changed: **2 / 2215**; cells above `0.0042`: **15 / 19443** (largest cell-mean move: **0.013426**)
- Check F (5% double-run determinism on another node, **295** units):
  - Same-node repeat (`run_a` vs `run_b`): **295 / 295** exact (`max_abs_diff == 0.0`), **295 / 295** within `1e-12`, largest diff **0**
  - Cross-node (`run_a` vs original): **178 / 295** exact across all columns (`max_abs_diff == 0.0`), **261 / 295** exact on bounded score metrics (`<= 1e-12`: **262 / 295**), largest score diff **0.180692** (largest all-column diff **3.9727e+08**)
- Conditional Wave 2 exclusion: `2026-11_elixr_coreset_repro` (`0f5323c3`) excluded per `RUNBOOK.md` Section 2 because Step 2 embedding verification returned `MISMATCH` (`step3_executed = false`, zero production model units executed).
- Environment diffs vs `results/ENVIRONMENT_qml-medimage.txt`: **1**

## DoD #4: 10% Clean-Export Reproduction Summary by Folder

| Folder | Commit | Units (10% / N) | Diff Node | Exact / <=1e-12 | Max Unit Diff | Family Changed | Cells > 0.0042 | Max Cell Move | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2026-11_bands_disjoint_pool` | `15bf4350` | 83 / 828 | 83/83 | 51 / 78 | 1 | 0/96 | 0/1864 | 0.000018 | reproduced |
| `2026-11_bands_disjoint_pool_extra` | `7a78152f` | 119 / 1188 | 119/119 | 68 / 70 | 2.22324e+06 | 0/432 | 0/8580 | 0.000009 | reproduced |
| `2026-11_bands_disjoint_pool_vit` | `6eb5439f` | 42 / 414 | 42/42 | 42 / 42 | 0 | 0/96 | 0/2700 | 0.000018 | reproduced |
| `2026-11_favourable_regime_disjoint_pool` | `a399b8e0` | 110 / 1100 | 110/110 | 60 / 79 | 3.9727e+08 | 2/929 | 0/300 | 0.001050 | not reproduced |
| `2026-11_finite_shot_disjoint_pool` | `48614d30` | 22 / 216 | 22/22 | 15 / 21 | 1 | 0/70 | 0/312 | 0.000010 | reproduced |
| `2026-11_finite_shot_large_q_disjoint_pool` | `ed8102b7` | 18 / 180 | 18/18 | 6 / 18 | 1.67866e-13 | 0/62 | 0/260 | 0.000000 | reproduced |
| `2026-11_finite_shot_large_q_train_only` | `155c0fee` | 10 / 100 | 10/10 | 9 / 9 | 43 | 0/62 | 0/260 | 0.001839 | reproduced |
| `2026-11_interpretability_disjoint_pool` | `e3338950` | 24 / 232 | 24/24 | 7 / 8 | 0.0326573 | 0/36 | 0/88 | 0.000032 | reproduced |
| `2026-11_larger_n_disjoint_cpu` | `76d983d7` | 27 / 270 | 27/27 | 5 / 17 | 289 | 0/3 | 0/84 | 0.000661 | reproduced |
| `2026-11_pool_coverage` | `4781308a` | 1 / 1 | 1/1 | 1 / 1 | 0 | 0/11 | 0/33 | 0.000000 | reproduced |
| `2026-11_pool_provenance` | `1ac848c0` | 1 / 2 | 1/1 | 0 / 0 | 7.15256e-07 | 0/2 | 0/6 | 0.000000 | reproduced |
| `2026-11_repro_20_original` | `6a2c3b60` | 8 / 73 | 8/8 | 5 / 5 | 9999 | 0/410 | 15/4032 | 0.013426 | family verdicts reproduced, cell limit exceeded |
| `2026-11_scale_disjoint_pool` | `966587e2` | 119 / 1188 | 119/119 | 73 / 77 | 0.000572082 | 0/6 | 0/924 | 0.000032 | reproduced |

## Check F: 5% Double-Run Determinism on Another Node by Folder

| Folder | 5% Units | Same-Node Exact (0.0) | Same-Node <=1e-12 | Same-Node Max Score Diff | Cross-Node Score Exact (0.0) | Cross-Node Score <=1e-12 | Cross-Node Max Score Diff | Cross-Node Max All-Col Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2026-11_bands_disjoint_pool` | 42 | 42/42 | 42/42 | 0 | 42/42 | 42/42 | 0 | 1 |
| `2026-11_bands_disjoint_pool_extra` | 60 | 60/60 | 60/60 | 0 | 53/60 | 53/60 | 0.0066608 | 2.01093e+06 |
| `2026-11_bands_disjoint_pool_vit` | 21 | 21/21 | 21/21 | 0 | 21/21 | 21/21 | 0 | 0 |
| `2026-11_favourable_regime_disjoint_pool` | 55 | 55/55 | 55/55 | 0 | 47/55 | 47/55 | 0.0241687 | 3.9727e+08 |
| `2026-11_finite_shot_disjoint_pool` | 11 | 11/11 | 11/11 | 0 | 11/11 | 11/11 | 0 | 2.88658e-14 |
| `2026-11_finite_shot_large_q_disjoint_pool` | 9 | 9/9 | 9/9 | 0 | 9/9 | 9/9 | 0 | 1.67866e-13 |
| `2026-11_finite_shot_large_q_train_only` | 5 | 5/5 | 5/5 | 0 | 4/5 | 4/5 | 0.138889 | 43 |
| `2026-11_interpretability_disjoint_pool` | 12 | 12/12 | 12/12 | 0 | 4/12 | 5/12 | 0.0115607 | 0.02 |
| `2026-11_larger_n_disjoint_cpu` | 14 | 14/14 | 14/14 | 0 | 7/14 | 7/14 | 0.0225 | 289 |
| `2026-11_pool_coverage` | 1 | 1/1 | 1/1 | 0 | 1/1 | 1/1 | 0 | 0 |
| `2026-11_pool_provenance` | 1 | 1/1 | 1/1 | 0 | 0/1 | 0/1 | 2.27027e-11 | 7.15256e-07 |
| `2026-11_repro_20_original` | 4 | 4/4 | 4/4 | 0 | 3/4 | 3/4 | 0.180692 | 13 |
| `2026-11_scale_disjoint_pool` | 60 | 60/60 | 60/60 | 0 | 59/60 | 59/60 | 0.000354522 | 0.000354522 |
