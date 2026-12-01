# 3-encoder (33-cell) disjoint-pool bands summary (post hoc)

- **3-encoder outcome (`train_only`, test F1, 11 primary families vs stored seeds 0-9)**: **PARTLY** (`9/11` matched)
- **2-encoder outcome side by side (`results/2026-11_bands_disjoint_pool/`)**: **PARTLY** (`9/11` matched)
- **ViT-B/32 full-overlap equality check**: `n = 42837`, `max_abs_diff = 0.571975`, `mean_abs_diff = 0.003218`, `min_cosine = 0.999267`, `mean_cosine = 0.9999961`

## Primary `train_only` test F1 and AUC (3 encoders / 33 cells vs 2 encoders / 22 cells)

| Group | Family | Primary? | 3-enc Cells | 3-enc F1 diff [90% CI] | 3-enc Holm p | 3-enc F1 Verdict | 2-enc F1 diff (Verdict) | Stored s0-9 / s10-19 | 3-enc AUC diff [90% CI] | 3-enc AUC Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| `BandA` | `A` | Yes | 33 | `+0.1532 [+0.1415, +0.1650]` | `0.0000` | **ahead** | `+0.1489` (ahead) | ahead / ahead | `+0.0135 [+0.0085, +0.0189]` | ahead |
| `BandA_desc` | `A-rbf` | No | 33 | `-0.0430 [-0.0470, -0.0394]` | `0.0000` | **behind** | `-0.0465` (behind) | behind / behind | `+0.0001 [-0.0018, +0.0020]` | not separated |
| `BandB` | `B1` | Yes | 33 | `-0.0010 [-0.0042, +0.0023]` | `1.0000` | **not separated** | `+0.0011` (not separated) | not separated / not separated | `-0.0027 [-0.0051, -0.0002]` | not separated |
| `BandB` | `B2` | Yes | 33 | `+0.0003 [-0.0011, +0.0016]` | `1.0000` | **not separated** | `+0.0004` (not separated) | not separated / not separated | `+0.0010 [+0.0001, +0.0017]` | not separated |
| `BandB` | `B3` | Yes | 33 | `-0.0020 [-0.0042, +0.0001]` | `0.6297` | **not separated** | `-0.0017` (not separated) | not separated / not separated | `-0.0024 [-0.0039, -0.0009]` | not separated |
| `BandB` | `B4` | Yes | 33 | `-0.0015 [-0.0030, +0.0000]` | `0.6297` | **not separated** | `-0.0011` (not separated) | not separated / not separated | `-0.0001 [-0.0010, +0.0007]` | not separated |
| `BandB` | `B5` | Yes | 33 | `-0.0002 [-0.0035, +0.0027]` | `1.0000` | **not separated** | `-0.0019` (not separated) | not separated / not separated | `+0.0035 [+0.0010, +0.0061]` | not separated |
| `BandB` | `B6` | Yes | 33 | `-0.0025 [-0.0045, -0.0006]` | `0.3476` | **not separated** | `-0.0040` (not separated) | not separated / not separated | `+0.0001 [-0.0012, +0.0014]` | not separated |
| `BandC` | `C-pca` | No | 12 | `+0.0024 [-0.0008, +0.0059]` | `0.2639` | **not separated** | `+0.0024` (not separated) | not separated / not separated | `+0.0010 [-0.0006, +0.0027]` | not separated |
| `BandC` | `C-full` | No | 12 | `-0.0298 [-0.0372, -0.0225]` | `0.0001` | **behind** | `-0.0298` (behind) | behind / behind | `-0.0390 [-0.0465, -0.0318]` | behind |
| `BandC` | `C-pooled` | Yes | 12 | `-0.0273 [-0.0349, -0.0198]` | `0.0001` | **behind** | `-0.0273` (behind) | behind / behind | `-0.0362 [-0.0439, -0.0293]` | behind |
| `TunedQ_head` | `D-b1` | Yes | 33 | `+0.0030 [+0.0012, +0.0049]` | `0.0414` | **ahead** | `+0.0034` (ahead) | not separated / not separated | `+0.0027 [+0.0013, +0.0041]` | ahead |
| `TunedQ_head` | `T-rbf` | Yes | 33 | `+0.0010 [+0.0001, +0.0020]` | `0.1074` | **not separated** | `+0.0017` (ahead) | behind / not separated | `+0.0003 [-0.0002, +0.0007]` | not separated |
| `TunedQ_head` | `T-pool` | Yes | 33 | `-0.0266 [-0.0328, -0.0205]` | `0.0001` | **behind** | `-0.0278` (behind) | behind / behind | `-0.0389 [-0.0454, -0.0325]` | behind |
| `TunedQ_sec` | `T-pca` | No | 33 | `+0.0022 [+0.0007, +0.0036]` | `0.1044` | **not separated** | `+0.0026` (not separated) | not separated / not separated | `+0.0007 [+0.0000, +0.0013]` | not separated |
| `TunedQ_sec` | `T-full` | No | 33 | `-0.0283 [-0.0343, -0.0224]` | `0.0002` | **behind** | `-0.0290` (behind) | behind / n/a | `-0.0416 [-0.0481, -0.0353]` | behind |
| `TunedQ_sec` | `D-b025` | No | 33 | `+0.0036 [+0.0015, +0.0056]` | `0.0751` | **not separated** | `+0.0056` (ahead) | not separated / n/a | `+0.0002 [-0.0011, +0.0013]` | not separated |
| `TunedQ_sec` | `U-rbf` | No | 33 | `-0.0020 [-0.0042, +0.0001]` | `0.3026` | **not separated** | `-0.0017` (not separated) | not separated / n/a | `-0.0024 [-0.0039, -0.0009]` | not separated |
| `TunedQ_sec` | `U-pool` | No | 33 | `-0.0297 [-0.0363, -0.0230]` | `0.0002` | **behind** | `-0.0312` (behind) | behind / n/a | `-0.0416 [-0.0479, -0.0356]` | behind |
| `TunedQ_sec` | `U025-rbf` | No | 33 | `-0.0025 [-0.0045, -0.0006]` | `0.1738` | **not separated** | `-0.0040` (not separated) | not separated / n/a | `+0.0001 [-0.0012, +0.0014]` | not separated |
| `TunedQ_sec` | `U025-pool` | No | 33 | `-0.0302 [-0.0369, -0.0235]` | `0.0002` | **behind** | `-0.0334` (behind) | behind / n/a | `-0.0391 [-0.0461, -0.0323]` | behind |
| `TunedQ_sec` | `Tb-rbf` | No | 33 | `+0.0012 [-0.0001, +0.0024]` | `0.3026` | **not separated** | `+0.0017` (not separated) | not separated / n/a | `-0.0001 [-0.0008, +0.0005]` | not separated |
| `TunedQ_sec` | `T-pool-6` | No | 6 | `-0.0264 [-0.0337, -0.0192]` | `0.0004` | **behind** | `-0.0264` (behind) | behind / n/a | `-0.0341 [-0.0419, -0.0271]` | behind |
| `TunedQ_sec` | `U-pool-6` | No | 6 | `-0.0271 [-0.0349, -0.0195]` | `0.0005` | **behind** | `-0.0271` (behind) | behind / n/a | `-0.0378 [-0.0452, -0.0309]` | behind |
