# Cross-Node Echocardiography GroupKFold(3) and S9_rerun Fit Verification Summary (`CAV-09`)

- **Overall Verdict (`decision.json`)**: **`ECHO_CROSS_NODE_REPRODUCED`**
- **Reference (`S9_rerun`)**: `node3800` (`Intel(R) Xeon(R) Gold 5218R CPU @ 2.10GHz`, Cascade Lake 20-core, `avx512f=True`, `NVIDIA RTX A6000`)
- **Total `GroupKFold(3)` row-fold differences across all tested distinct CPU families**: **`0`** (`0` differing tasks out of `80` tasks per arm)
- **Max `|d_auc|` (test AUC diff vs `S9_rerun`)**: **`3.026e-05`** (threshold `<= 0.0042` and `<= 0.001`)
- **Max `|d_cv_auc|` (selected inner-CV AUC diff vs `S9_rerun`)**: **`5.284e-05`** (threshold `<= 0.0042`)
- **Max inner-CV cell diff across `12,960` grid cells per arm**: **`8.935e-05`** (threshold `<= 0.0042`)
- **Max per-row decision-value diff vs `S9_rerun`**: **`4.117e-03`** (threshold `<= 0.0042`)
- **Total verdict changes (`32` echo cells + `4` full-pool reading rows per arm)**: **`0`**

## Per-Architecture Summary

| Arm Tag | Hosts | CPU Model (`lscpu`) | Tasks | Fold Diff Rows | Same Hyper | Max `|d_auc|` | Max `|d_cv_auc|` | Max CV Cell Diff | Max Score Diff | Cell Verdicts | Reading Verdicts | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `amd_epyc_zen4` | `node1620,node1629,node1631,node1911,node2511` | `AMD EPYC 9474F 48-Core Processor; AMD EPYC 9654 96-Core Processor` | `80/80` | `0` (`0/80` tasks) | `240 of 240` | `3.03e-05` | `3.62e-05` | `8.89e-05` | `4.12e-03` | `32 of 32` | `4 of 4` | **`True`** |
| `intel_xeon_gen4_5` | `node2703,node2902,node3004,node3005,node3201` | `INTEL(R) XEON(R) PLATINUM 8562Y+; INTEL(R) XEON(R) PLATINUM 8568Y+; INTEL(R) XEON(R) PLATINUM 8580; Intel(R) Xeon(R) Platinum 8462Y+` | `80/80` | `0` (`0/80` tasks) | `240 of 240` | `3.03e-05` | `5.28e-05` | `8.93e-05` | `3.90e-03` | `32 of 32` | `4 of 4` | **`True`** |

## Primary Full-Pool Reading Rows (`compare_reading.csv`)

| Arm Tag | Label | Encoder | `d_cv` (S9R / Node) | Gap `Q - RBF` (S9R / Node) | 90% CI Node | Verdict (S9R / Node) | Level w/ LR | Same Verdict |
|---|---|---|---|---|---|---|---|---|
| `amd_epyc_zen4` | `gender` | `vjepa2-vitl` | `full` / `full` | `-0.00002` / `-0.00002` | `[-0.00018, +0.00012]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `amd_epyc_zen4` | `gender` | `vjepa2.1-vitl-mimic-pt-100` | `full` / `full` | `+0.00010` / `+0.00010` | `[-0.00001, +0.00021]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `amd_epyc_zen4` | `ins` | `vjepa2-vitl` | `full` / `full` | `-0.00002` / `-0.00001` | `[-0.00018, +0.00016]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `amd_epyc_zen4` | `ins` | `vjepa2.1-vitl-mimic-pt-100` | `full` / `full` | `+0.00013` / `+0.00012` | `[-0.00005, +0.00030]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `intel_xeon_gen4_5` | `gender` | `vjepa2-vitl` | `full` / `full` | `-0.00002` / `-0.00002` | `[-0.00018, +0.00012]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `intel_xeon_gen4_5` | `gender` | `vjepa2.1-vitl-mimic-pt-100` | `full` / `full` | `+0.00010` / `+0.00009` | `[-0.00002, +0.00020]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `intel_xeon_gen4_5` | `ins` | `vjepa2-vitl` | `full` / `full` | `-0.00002` / `-0.00000` | `[-0.00018, +0.00017]` | `equivalent` / `equivalent` | `True` | **`1`** |
| `intel_xeon_gen4_5` | `ins` | `vjepa2.1-vitl-mimic-pt-100` | `full` / `full` | `+0.00013` / `+0.00012` | `[-0.00004, +0.00030]` | `equivalent` / `equivalent` | `True` | **`1`** |
