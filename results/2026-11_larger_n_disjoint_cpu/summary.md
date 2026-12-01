# Summary: CPU-Reproducible 16,000-Row Coreset Selections and Patient-Disjoint Random Draws (Item A, Post Hoc)

- **CPU DeepCore `N = 16,000` selection reproducibility (`GradMatch` & `Uncertainty`, 5 draws each)**: **`True`** (`min repeat overlap = 1.0000`, `max differing rows = 0` of `16,000`).
- **Coreset minus random at `N = 16,000` on CPU (`coreset_vs_random_16k_summary.csv`)**: `0 of 12` cells exceed `+-0.005` AUC with CI excluding `0` if `cpu_coreset_cells_mattering_0005 == 0` (observed: `0 of 12`, matching stored `S6` GPU `0 of 12`).
- **16,000-row CPU equivalence verdict (`quantum_tuned - rbf_tuned`, margin `0.005` AUC)**: **`EQUIVALENT AT 16K CPU`** (Arm B disjoint `16k/4k` blocks: `6/6`; Arm A disjoint random `16k`: `6/6`; Arm C CPU `GradMatch` `16k`: `6/6`; Arm C CPU `Uncertainty` `16k`: `6/6`).

## Coreset vs Random Summary at `N = 16,000` (CPU vs Stored GPU S6)

| Method | CPU higher / lower | CPU mean [min, max] change | Stored S6 GPU higher / lower | Stored S6 GPU mean [min, max] change |
|---|:---:|---|:---:|---|
| GradMatch | 0 / 0 | `-0.0008 [-0.0015, +0.0001]` | 0 / 0 | `+0.0001 [-0.0007, +0.0009]` |
| Uncertainty | 0 / 0 | `-0.0006 [-0.0014, +0.0001]` | 0 / 0 | `-0.0002 [-0.0013, +0.0006]` |

## All Cell Summaries (`cells_summary.csv`)

| Arm | Encoder | q | N_train | K | Q AUC | RBF AUC | AUC diff [90% test boot CI] | Holm p_eq | Equiv 0.005 |
|---|---|---:|---:|---:|---:|---:|---|---:|:---:|
| `cpu_gradmatch_16k` | `medsiglip-v2` | 8 | 16000 | 5 | 0.7328 | 0.7330 | `-0.0002 [-0.0007, +0.0004]` | 0.0030 | yes |
| `cpu_gradmatch_16k` | `medsiglip-v2` | 12 | 16000 | 5 | 0.7591 | 0.7597 | `-0.0005 [-0.0009, -0.0001]` | 0.0030 | yes |
| `cpu_gradmatch_16k` | `medsiglip-v2` | 16 | 16000 | 5 | 0.7611 | 0.7618 | `-0.0007 [-0.0011, -0.0002]` | 0.0030 | yes |
| `cpu_gradmatch_16k` | `rad-dino` | 8 | 16000 | 5 | 0.7116 | 0.7131 | `-0.0015 [-0.0021, -0.0009]` | 0.0030 | yes |
| `cpu_gradmatch_16k` | `rad-dino` | 12 | 16000 | 5 | 0.7149 | 0.7159 | `-0.0010 [-0.0018, -0.0002]` | 0.0030 | yes |
| `cpu_gradmatch_16k` | `rad-dino` | 16 | 16000 | 5 | 0.7245 | 0.7262 | `-0.0017 [-0.0025, -0.0009]` | 0.0030 | yes |
| `cpu_uncertainty_16k` | `medsiglip-v2` | 8 | 16000 | 5 | 0.7356 | 0.7356 | `+0.0000 [-0.0005, +0.0005]` | 0.0030 | yes |
| `cpu_uncertainty_16k` | `medsiglip-v2` | 12 | 16000 | 5 | 0.7591 | 0.7599 | `-0.0008 [-0.0013, -0.0003]` | 0.0030 | yes |
| `cpu_uncertainty_16k` | `medsiglip-v2` | 16 | 16000 | 5 | 0.7614 | 0.7616 | `-0.0002 [-0.0005, +0.0002]` | 0.0030 | yes |
| `cpu_uncertainty_16k` | `rad-dino` | 8 | 16000 | 5 | 0.7195 | 0.7208 | `-0.0013 [-0.0020, -0.0006]` | 0.0030 | yes |
| `cpu_uncertainty_16k` | `rad-dino` | 12 | 16000 | 5 | 0.7289 | 0.7302 | `-0.0012 [-0.0018, -0.0006]` | 0.0030 | yes |
| `cpu_uncertainty_16k` | `rad-dino` | 16 | 16000 | 5 | 0.7336 | 0.7347 | `-0.0011 [-0.0018, -0.0004]` | 0.0030 | yes |
| `disjoint_blocks_16k` | `medsiglip-v2` | 8 | 16000 | 2 | 0.7287 | 0.7288 | `-0.0000 [-0.0006, +0.0005]` | 0.0030 | yes |
| `disjoint_blocks_16k` | `medsiglip-v2` | 12 | 16000 | 2 | 0.7561 | 0.7560 | `+0.0001 [-0.0003, +0.0005]` | 0.0030 | yes |
| `disjoint_blocks_16k` | `medsiglip-v2` | 16 | 16000 | 2 | 0.7589 | 0.7585 | `+0.0004 [-0.0002, +0.0011]` | 0.0030 | yes |
| `disjoint_blocks_16k` | `rad-dino` | 8 | 16000 | 2 | 0.7265 | 0.7271 | `-0.0006 [-0.0014, +0.0004]` | 0.0030 | yes |
| `disjoint_blocks_16k` | `rad-dino` | 12 | 16000 | 2 | 0.7402 | 0.7403 | `-0.0001 [-0.0008, +0.0006]` | 0.0030 | yes |
| `disjoint_blocks_16k` | `rad-dino` | 16 | 16000 | 2 | 0.7517 | 0.7506 | `+0.0011 [+0.0002, +0.0020]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 8 | 2000 | 18 | 0.7303 | 0.7295 | `+0.0008 [+0.0003, +0.0013]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 12 | 2000 | 18 | 0.7528 | 0.7524 | `+0.0004 [+0.0000, +0.0009]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 16 | 2000 | 18 | 0.7535 | 0.7536 | `-0.0001 [-0.0004, +0.0003]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 8 | 2000 | 18 | 0.7148 | 0.7146 | `+0.0002 [-0.0002, +0.0005]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 12 | 2000 | 18 | 0.7250 | 0.7249 | `+0.0001 [-0.0003, +0.0004]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 16 | 2000 | 18 | 0.7305 | 0.7311 | `-0.0006 [-0.0010, -0.0002]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 8 | 4000 | 9 | 0.7326 | 0.7323 | `+0.0003 [-0.0001, +0.0006]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 12 | 4000 | 9 | 0.7557 | 0.7552 | `+0.0006 [-0.0000, +0.0012]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 16 | 4000 | 9 | 0.7582 | 0.7582 | `+0.0000 [-0.0003, +0.0004]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 8 | 4000 | 9 | 0.7188 | 0.7196 | `-0.0007 [-0.0013, -0.0002]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 12 | 4000 | 9 | 0.7296 | 0.7298 | `-0.0001 [-0.0006, +0.0003]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 16 | 4000 | 9 | 0.7371 | 0.7377 | `-0.0006 [-0.0011, -0.0001]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 8 | 8000 | 4 | 0.7350 | 0.7348 | `+0.0001 [-0.0003, +0.0006]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 12 | 8000 | 4 | 0.7590 | 0.7590 | `+0.0000 [-0.0004, +0.0005]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 16 | 8000 | 4 | 0.7609 | 0.7611 | `-0.0002 [-0.0006, +0.0003]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 8 | 8000 | 4 | 0.7211 | 0.7214 | `-0.0003 [-0.0011, +0.0006]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 12 | 8000 | 4 | 0.7329 | 0.7340 | `-0.0010 [-0.0015, -0.0006]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 16 | 8000 | 4 | 0.7415 | 0.7419 | `-0.0005 [-0.0014, +0.0004]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 8 | 16000 | 2 | 0.7366 | 0.7352 | `+0.0014 [+0.0004, +0.0024]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 12 | 16000 | 2 | 0.7609 | 0.7608 | `+0.0000 [-0.0003, +0.0004]` | 0.0030 | yes |
| `s5_disjoint_train` | `medsiglip-v2` | 16 | 16000 | 2 | 0.7630 | 0.7632 | `-0.0002 [-0.0008, +0.0004]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 8 | 16000 | 2 | 0.7225 | 0.7233 | `-0.0008 [-0.0016, -0.0000]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 12 | 16000 | 2 | 0.7355 | 0.7366 | `-0.0011 [-0.0020, -0.0003]` | 0.0030 | yes |
| `s5_disjoint_train` | `rad-dino` | 16 | 16000 | 2 | 0.7448 | 0.7450 | `-0.0002 [-0.0006, +0.0003]` | 0.0030 | yes |
