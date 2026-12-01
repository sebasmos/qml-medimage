# Finite-shot sweep above 64 qubits with training-only scaling (post hoc)

- Units completed: **100 / 100** (10 cells: `q` in `{96, 128, 256, 512, full}` for `rad-dino` and `medsiglip-v2`, `beta = 1/sqrt(q/16)`, seeds `0..9`).
- Units with training-only features identical to transductive: **0 / 100**.
- **T1 (4,096 shots, PSD, `[-0.02, +0.02]` F1)**: **8 / 10** cells inside margin (stored transductive: **9 / 10**). Cells outside: ['medsiglip-v2 q=96: -0.0164 [-0.0284, -0.0045]', 'medsiglip-v2 q=256: -0.0100 [-0.0213, +0.0013]'].
- **T2 (`S_tol` vs stored)**: PSD unchanged in **8 / 10** (moved: ['rad-dino q=512: 4096 -> 1024', 'medsiglip-v2 q=256: 4096 -> 16384']); raw unchanged in **8 / 10** (moved: ['rad-dino q=512: 4096 -> 1024', 'medsiglip-v2 q=256: 4096 -> 16384']).
- **T3 (parity vs tuned RBF, PSD, Holm F1)**: **0** `(cell, level)` pairs ahead; behind by level: `{'exact': 1, 'psd_64': 10, 'psd_256': 10, 'psd_1024': 10, 'psd_4096': 7, 'psd_16384': 4}` (stored: `{'exact': 0, 'psd_64': 10, 'psd_256': 10, 'psd_1024': 10, 'psd_4096': 8, 'psd_16384': 1}`).

## Per-cell T1 and T2 (PSD arm, test F1)

| Model | q | S_tol (`train_only`) | S_tol (stored) | 4,096 shots delta [90% CI] |
|---|---|---|---|---|
| `rad-dino` | `96` | `4096` | `4096` | `-0.0089 [-0.0159, -0.0018]` |
| `rad-dino` | `128` | `4096` | `4096` | `-0.0005 [-0.0105, +0.0095]` |
| `rad-dino` | `256` | `4096` | `4096` | `-0.0011 [-0.0153, +0.0130]` |
| `rad-dino` | `512` | `1024` | `4096` | `-0.0035 [-0.0120, +0.0050]` |
| `rad-dino` | `full` | `4096` | `4096` | `+0.0002 [-0.0093, +0.0097]` |
| `medsiglip-v2` | `96` | `16384` | `16384` | `-0.0164 [-0.0284, -0.0045]` |
| `medsiglip-v2` | `128` | `4096` | `4096` | `-0.0085 [-0.0176, +0.0006]` |
| `medsiglip-v2` | `256` | `16384` | `4096` | `-0.0100 [-0.0213, +0.0013]` |
| `medsiglip-v2` | `512` | `4096` | `4096` | `-0.0052 [-0.0162, +0.0057]` |
| `medsiglip-v2` | `full` | `4096` | `4096` | `+0.0009 [-0.0050, +0.0068]` |

## Limits

- Post hoc sensitivity analysis on the stored 10 GradMatch seeds (`0..9`) of `results/2026-11_finite_shot_large_q`.
- Ideal-device binomial shot noise only; quantum SVM fixed at `C = 1` balanced; tuned RBF comparator on its original 20-point grid.
- Aggregates only; zero patient IDs, embeddings, or per-row scores.
