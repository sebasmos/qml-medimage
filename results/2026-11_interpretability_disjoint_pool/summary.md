# Summary: Retuned Interpretability Supplement on 20 Original Subsets and 18 Random Groups (Item C, Post Hoc)

- **20 Original Subsets (`original_20`, retuned per seed `0..19`)**: **`HOLDS`** (`14/14` primary S8 encoder verdicts match stored S8; age-only spline beats QSVM with 90% CI `< 0` in `6/6` cells).
- **18 Random Groups (`groups_18`, retuned per group `0..17`)**: **`HOLDS`** (`14/14` primary S8 encoder verdicts match stored S8; age-only spline beats QSVM with 90% CI `< 0` in `6/6` cells).
- **Side-by-side agreement (`20 subsets` vs `18 groups`)**: `16 of 16` S8 encoder verdicts identical.
- **CNOT-removal test AUC change (`noCX_retuned - entangled_retuned`)**: `20 subsets` `-0.0004` to `+0.0010`; `18 groups` `-0.0012` to `+0.0025`.

## Table S8 Side-by-Side (`readings_s8_summary.csv`)

| Reading | Encoder | 20 Original Subsets (retuned) | 18 Random Groups (retuned) | Diff (18 - 20) |
|---|---|:---:|:---:|---:|
| `R1` | `medsiglip-v2` | 3 of 3 (supported, `0.988`) | 3 of 3 (supported, `0.992`) | `+0.0039` |
| `R1` | `rad-dino` | 3 of 3 (supported, `0.991`) | 3 of 3 (supported, `0.998`) | `+0.0070` |
| `R3` | `medsiglip-v2` | 3 of 3 (supported, `0.358`) | 3 of 3 (supported, `0.374`) | `+0.0168` |
| `R3` | `rad-dino` | 3 of 3 (supported, `0.329`) | 3 of 3 (supported, `0.365`) | `+0.0357` |
| `R4` | `medsiglip-v2` | 3 of 3 (supported, `0.604`) | 3 of 3 (supported, `0.619`) | `+0.0147` |
| `R4` | `rad-dino` | 3 of 3 (supported, `0.757`) | 3 of 3 (supported, `0.660`) | `-0.0967` |
| `R7` | `medsiglip-v2` | 0 of 3 (not supported, `0.003`) | 0 of 3 (not supported, `0.004`) | `+0.0007` |
| `R7` | `rad-dino` | 0 of 3 (not supported, `-0.000`) | 0 of 3 (not supported, `0.002`) | `+0.0019` |
| `R8` | `medsiglip-v2` | 0 of 3 (not supported, `-0.000`) | 0 of 3 (not supported, `-0.000`) | `-0.0001` |
| `R8` | `rad-dino` | 0 of 3 (not supported, `-0.000`) | 0 of 3 (not supported, `-0.000`) | `-0.0002` |
| `R5` | `medsiglip-v2` | 2 of 3 (mixed, `-0.187`) | 1 of 3 (mixed, `-0.080`) | `+0.1062` |
| `R5` | `rad-dino` | 1 of 3 (mixed, `-0.125`) | 2 of 3 (mixed, `-0.170`) | `-0.0451` |
| `R6` | `medsiglip-v2` | 0 of 3 (not supported, `-0.016`) | 0 of 3 (not supported, `-0.006`) | `+0.0104` |
| `R6` | `rad-dino` | 0 of 3 (not supported, `0.030`) | 0 of 3 (not supported, `0.031`) | `+0.0012` |
| `R2` | `medsiglip-v2` | 0 of 1 (not supported, `1.000`) | 0 of 1 (not supported, `1.000`) | `+0.0001` |
| `R2` | `rad-dino` | 0 of 1 (not supported, `1.000`) | 0 of 1 (not supported, `1.000`) | `-0.0000` |

## Table S9b Side-by-Side (`readings_s9b_summary.csv`)

| Check | Encoder | 20 Original Subsets (retuned) | 18 Random Groups (retuned) | Diff (18 - 20) |
|---|---|:---:|:---:|---:|
| `R-A1` | `medsiglip-v2` | 3 of 3 (supported, `0.614`) | 3 of 3 (supported, `0.597`) | `-0.0163` |
| `R-A1` | `rad-dino` | 3 of 3 (supported, `0.509`) | 3 of 3 (supported, `0.545`) | `+0.0364` |
| `R-N1` | `medsiglip-v2` | 3 of 3 (supported, `0.702`) | 3 of 3 (supported, `0.704`) | `+0.0020` |
| `R-N1` | `rad-dino` | 3 of 3 (supported, `0.601`) | 3 of 3 (supported, `0.597`) | `-0.0038` |
| `R-N2` | `medsiglip-v2` | 0 of 3 (not supported, `0.365`) | 0 of 3 (not supported, `0.374`) | `+0.0096` |
| `R-N2` | `rad-dino` | 0 of 3 (not supported, `0.340`) | 0 of 3 (not supported, `0.365`) | `+0.0250` |
| `R-N3` | `medsiglip-v2` | 0 of 3 (not supported, `0.988`) | 2 of 3 (mixed, `0.992`) | `+0.0039` |
| `R-N3` | `rad-dino` | 0 of 3 (not supported, `0.991`) | 3 of 3 (supported, `0.998`) | `+0.0070` |
| `R-N4` | `medsiglip-v2` | 0 of 3 (not supported, `0.067`) | 0 of 3 (not supported, `0.096`) | `+0.0293` |
| `R-N4` | `rad-dino` | 0 of 3 (not supported, `0.101`) | 0 of 3 (not supported, `0.115`) | `+0.0142` |
| `R-B1` | `medsiglip-v2` | 3 of 3 (supported, `0.356`) | 3 of 3 (supported, `0.368`) | `+0.0121` |
| `R-B1` | `rad-dino` | 0 of 3 (not supported, `0.282`) | 3 of 3 (supported, `0.321`) | `+0.0397` |
| `R-B2` | `medsiglip-v2` | 3 of 3 (supported, `0.685`) | 3 of 3 (supported, `0.686`) | `+0.0010` |
| `R-B2` | `rad-dino` | 3 of 3 (supported, `0.572`) | 3 of 3 (supported, `0.560`) | `-0.0111` |
| `R-B3` | `medsiglip-v2` | 3 of 3 (supported, `0.423`) | 3 of 3 (supported, `0.496`) | `+0.0733` |
| `R-B3` | `rad-dino` | 3 of 3 (supported, `0.592`) | 3 of 3 (supported, `0.661`) | `+0.0693` |
| `R-B4` | `medsiglip-v2` | 3 of 3 (supported, `0.467`) | 3 of 3 (supported, `0.467`) | `+0.0001` |
| `R-B4` | `rad-dino` | 3 of 3 (supported, `0.291`) | 3 of 3 (supported, `0.284`) | `-0.0061` |
| `R-D1` | `medsiglip-v2` | 2 of 3 (mixed, `-0.187`) | 0 of 3 (not supported, `-0.080`) | `+0.1062` |
| `R-D1` | `rad-dino` | 0 of 3 (not supported, `-0.125`) | 1 of 3 (mixed, `-0.170`) | `-0.0451` |

## Table F1 Age-Link Partial Correlations Side-by-Side (`f1_age_link_summary.csv`)

| Quantity | Controlled for | Encoder | 20 Subsets min |r| (lo90; >=0.3) | 18 Groups min |r| (lo90; >=0.3) | Diff |
|---|---|---|---|---|---:|
| Quantum decision function | none | `medsiglip-v2` | `0.622` (`0.610`; 3 of 3) | `0.637` (`0.623`; 3 of 3) | `+0.016` |
| Quantum decision function | none | `rad-dino` | `0.568` (`0.552`; 3 of 3) | `0.554` (`0.541`; 3 of 3) | `-0.014` |
| Quantum decision function | view and portable | `medsiglip-v2` | `0.602` (`0.589`; 3 of 3) | `0.615` (`0.597`; 3 of 3) | `+0.013` |
| Quantum decision function | view and portable | `rad-dino` | `0.534` (`0.514`; 3 of 3) | `0.511` (`0.497`; 3 of 3) | `-0.023` |
| Quantum decision function | view, portable, sex and race | `medsiglip-v2` | `0.589` (`0.572`; 3 of 3) | `0.604` (`0.587`; 3 of 3) | `+0.015` |
| Quantum decision function | view, portable, sex and race | `rad-dino` | `0.528` (`0.510`; 3 of 3) | `0.503` (`0.486`; 3 of 3) | `-0.026` |
| Most important component | none | `medsiglip-v2` | `0.350` (`0.329`; 3 of 3) | `0.367` (`0.351`; 3 of 3) | `+0.017` |
| Most important component | none | `rad-dino` | `0.321` (`0.301`; 3 of 3) | `0.359` (`0.339`; 3 of 3) | `+0.039` |
| Most important component | view and portable | `medsiglip-v2` | `0.343` (`0.317`; 3 of 3) | `0.365` (`0.343`; 3 of 3) | `+0.021` |
| Most important component | view and portable | `rad-dino` | `0.267` (`0.233`; 0 of 3) | `0.308` (`0.280`; 1 of 3) | `+0.041` |
| Most important component | view, portable, sex and race | `medsiglip-v2` | `0.341` (`0.317`; 3 of 3) | `0.356` (`0.331`; 3 of 3) | `+0.014` |
| Most important component | view, portable, sex and race | `rad-dino` | `0.263` (`0.233`; 0 of 3) | `0.296` (`0.268`; 0 of 3) | `+0.033` |
