# Finite-shot sweep above 64 qubits on 18 patient-disjoint pool subsets with training-only scaling (post hoc)

- Units completed: **180 / 180** (10 large-q cells x 18 disjoint subsets of 2,370 patients, `train_only` MinMax).
- **T1 (4,096 shots, PSD, `[-0.02, +0.02]` F1)**: **10 / 10** inside margin by 90% subset bootstrap (**10 / 10** by Student `t` 90% CI; 10-seed `finite_shot_large_q_train_only`: **8 / 10**; stored transductive: **9 / 10**). Outside boot90: ['none'].
- **T2 (`S_tol` PSD boot90 vs 10-seed `finite_shot_large_q_train_only`)**: **7 / 10** cells match.
- **T3 (parity vs tuned RBF, PSD, Holm F1)**: **0** `(cell, level)` pairs ahead; behind by level: `{'exact': 4, 'psd_64': 10, 'psd_256': 10, 'psd_1024': 10, 'psd_4096': 9, 'psd_16384': 8}`.

## Per-cell 4,096-shot PSD F1 difference and S_tol

| Model | q | S_tol (boot90) | S_tol (10-seed train_only) | 4,096 shots delta [boot90 CI] |
|---|---|---|---|---|
| `rad-dino` | `96` | `4096` | `4096` | `-0.0130 [-0.0172, -0.0088]` |
| `rad-dino` | `128` | `4096` | `4096` | `-0.0117 [-0.0164, -0.0074]` |
| `rad-dino` | `256` | `4096` | `4096` | `-0.0085 [-0.0140, -0.0032]` |
| `rad-dino` | `512` | `4096` | `1024` | `-0.0021 [-0.0070, +0.0024]` |
| `rad-dino` | `full` | `4096` | `4096` | `-0.0102 [-0.0157, -0.0044]` |
| `medsiglip-v2` | `96` | `4096` | `16384` | `-0.0052 [-0.0101, +0.0001]` |
| `medsiglip-v2` | `128` | `4096` | `4096` | `-0.0059 [-0.0114, -0.0001]` |
| `medsiglip-v2` | `256` | `4096` | `16384` | `-0.0053 [-0.0140, +0.0037]` |
| `medsiglip-v2` | `512` | `4096` | `4096` | `-0.0081 [-0.0140, -0.0019]` |
| `medsiglip-v2` | `full` | `4096` | `4096` | `-0.0055 [-0.0096, -0.0015]` |

## Limits

- Post hoc rerun on 18 patient-disjoint subsets of the 42,837-patient pool.
- Ideal-device binomial shot noise only; quantum SVM fixed at `C = 1` balanced; tuned RBF comparator on its original 20-point grid.
- Aggregates only; zero patient IDs, embeddings, or per-row scores.
