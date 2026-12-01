# Finite-shot sweep on 18 patient-disjoint pool subsets with training-only scaling (post hoc)

- Units completed: **216 / 216** (12 cells x 18 disjoint subsets of 2,370 patients, `train_only` MinMax).
- **T1 (4,096 shots, PSD, `[-0.02, +0.02]` F1)**: **12 / 12** inside margin by 90% subset bootstrap (**12 / 12** by Student `t` 90% CI; stored 10-seed `finite_shot_train_only`: **12 / 12**). Outside boot90: ['none'].
- **T2 (`S_tol` PSD boot90 vs 10-seed `finite_shot_train_only`)**: **10 / 12** cells match.
- **T3 (parity vs tuned RBF, PSD, Holm F1)**: **0** `(cell, level)` pairs ahead; behind by level: `{'exact': 3, 'psd_64': 12, 'psd_256': 12, 'psd_1024': 12, 'psd_4096': 3, 'psd_16384': 3}`.
- Mean test AUC change at 1,024 shots (PSD): **-0.0219**.

## Per-cell 4,096-shot PSD F1 difference and S_tol

| Model | q | beta | S_tol (boot90) | S_tol (10-seed) | 4,096 shots delta [boot90 CI] |
|---|---|---|---|---|---|
| `rad-dino` | 4 | `1` | `4096` | `4096` | `-0.0095 [-0.0141, -0.0050]` |
| `rad-dino` | 8 | `1` | `4096` | `4096` | `-0.0049 [-0.0100, +0.0005]` |
| `rad-dino` | 12 | `1` | `4096` | `4096` | `-0.0065 [-0.0115, -0.0014]` |
| `rad-dino` | 16 | `1` | `4096` | `4096` | `-0.0026 [-0.0090, +0.0035]` |
| `rad-dino` | 64 | `1` | `1024` | `1024` | `+0.0017 [-0.0023, +0.0060]` |
| `rad-dino` | 64 | `1/sqrt(q/16)` | `4096` | `4096` | `-0.0040 [-0.0074, -0.0008]` |
| `medsiglip-v2` | 4 | `1` | `4096` | `4096` | `-0.0029 [-0.0080, +0.0017]` |
| `medsiglip-v2` | 8 | `1` | `4096` | `4096` | `-0.0072 [-0.0103, -0.0044]` |
| `medsiglip-v2` | 12 | `1` | `1024` | `4096` | `-0.0018 [-0.0065, +0.0030]` |
| `medsiglip-v2` | 16 | `1` | `1024` | `4096` | `-0.0042 [-0.0077, -0.0009]` |
| `medsiglip-v2` | 64 | `1` | `256` | `256` | `-0.0003 [-0.0037, +0.0031]` |
| `medsiglip-v2` | 64 | `1/sqrt(q/16)` | `4096` | `4096` | `-0.0057 [-0.0111, -0.0002]` |

## Limits

- Post hoc rerun on 18 patient-disjoint subsets of the 42,837-patient pool.
- Ideal-device binomial shot noise only; quantum SVM fixed at `C = 1` balanced; tuned RBF comparator on its original 20-point grid.
- Aggregates only; zero patient IDs, embeddings, or per-row scores.
