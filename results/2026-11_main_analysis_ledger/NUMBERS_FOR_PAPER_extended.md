# Extended Paper Numbers Ledger (T vs TO Side-by-Side on Both Designs)

Rows: **121** (exact 121 `row_id`s preserved) + **34** `EXT-*` rows in `paper_numbers_by_variant_post_part2.csv` (`155` total).

## Summary of `same_or_changed_T_vs_TO` (121 Ledger Rows)

- `SAME`: **96**
- `NOT_APPLICABLE`: **8**
- `NO_TO_RUN (Tier C)`: **2**
- `CHANGED`: **1**
- `SAME (negative control; 1/18 sub-contrast CHANGED)`: **1**
- `CHANGED (2/52 AUC contrasts; headline N1/N2 F1 SAME)`: **1**
- `CHANGED (9/122 cells incl FMNIST q=8 planted & Reading 1 count 2->1)`: **1**
- `CHANGED (1/70 vs linear; never ahead of RBF holds)`: **1**
- `CHANGED (4/640 cell contrasts; pooled/lead verdicts SAME)`: **1**
- `CHANGED (Cell 12 DYRK1A q=64 not replicated -> replicated)`: **1**
- `CHANGED (5/40 raw cells; 40/40 Holm SAME)`: **1**
- `CHANGED (14/180 Holm cells; 0 primary verdict changes)`: **1**
- `CHANGED (2/126 cells; 5/5 groups SAME)`: **1**
- `CHANGED (t07c fid_q64 not_run; t07d 10/176 fid boundary shifts; headline Stage A/B Reading 3 & 0 ahead SAME)`: **1**
- `CHANGED (1/12 primary cell; reading SAME)`: **1**
- `CHANGED (1/24 primary cell; reading SAME)`: **1**
- `CHANGED (10/96 4-class cell flips; 6/6 rule outcomes SAME)`: **1**
- `CHANGED (9/10 -> 8/10 at 4,096)`: **1**

## Summary of `same_or_changed` (`paper_numbers_by_variant_post_part2.csv`, 155 Rows)

- `SAME`: **119**
- `NOT_APPLICABLE`: **10**
- `CHANGED`: **3**
- `NO_TO_RUN (Tier C)`: **2**
- `SAME (negative control; 1/18 sub-contrast CHANGED)`: **1**
- `CHANGED (2/52 AUC contrasts; headline N1/N2 F1 SAME)`: **1**
- `CHANGED (9/122 cells incl FMNIST q=8 planted & Reading 1 count 2->1)`: **1**
- `CHANGED (1/70 vs linear; never ahead of RBF holds)`: **1**
- `CHANGED (4/640 cell contrasts; pooled/lead verdicts SAME)`: **1**
- `CHANGED (Cell 12 DYRK1A q=64 not replicated -> replicated)`: **1**
- `CHANGED (5/40 raw cells; 40/40 Holm SAME)`: **1**
- `CHANGED (14/180 Holm cells; 0 primary verdict changes)`: **1**
- `CHANGED (2/126 cells; 5/5 groups SAME)`: **1**
- `CHANGED (t07c fid_q64 not_run; t07d 10/176 fid boundary shifts; headline Stage A/B Reading 3 & 0 ahead SAME)`: **1**
- `CHANGED (1/12 primary cell; reading SAME)`: **1**
- `CHANGED (1/24 primary cell; reading SAME)`: **1**
- `CHANGED (10/96 4-class cell flips; 6/6 rule outcomes SAME)`: **1**
- `CHANGED (9/10 -> 8/10 at 4,096)`: **1**
- `PARTIAL_TO (bsp_r2/bsp_b1 TO on s20 & g18; 10 remaining maps Tier C)`: **1**
- `PARTIAL_TO (bsp_r2 widegrid TO on s20 & g18; 4 other maps Tier C)`: **1**
- `CHANGED (1/162 cell; census EXT-012 SAME)`: **1**
- `CHANGED (t07c reading & fid_q64 not_run)`: **1**
- `CHANGED (10/176 Holm-8 fid boundary shifts; headline Reading 3 SAME)`: **1**
- `CHANGED (3/240 diversity cells; stack readings SAME)`: **1**
- `CHANGED (27/1440 all-row cells; 0/12 criteria SAME)`: **1**

## Per-Row T vs TO Ledger Table (All 121 Rows)

| row_id | tier_group | variant_printed_today | verdict_T | verdict_TO | same_or_changed_T_vs_TO | to_commit |
| --- | --- | --- | --- | --- | --- | --- |
| `COH-01` | Tier 1b | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
| `COH-02` | Tier 1b | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
| `COH-03` | Tier 1b | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
| `COH-04` | Tier 1b | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
| `COH-05` | Tier 3a | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
| `T1-F1-A` | Tier 1b | T | ahead | s20/g18: ahead | **SAME** | `6eb5439f` |
| `T1-F1-Arbf` | Tier 1b | T | behind | s20/g18: behind | **SAME** | `6eb5439f` |
| `T1-F1-B1` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-B2` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-B3` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-B3-to` | Tier 1b | TO | no difference | s20: no difference | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-F1-B-maxci` | Tier 1b | T | descriptive | s20/g18: descriptive | **SAME** | `6eb5439f` |
| `T1-F1-B4` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-B5` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-B6` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-Cpca` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-F1-Cpool` | Tier 1b | T | behind | s20/g18: behind | **SAME** | `6eb5439f` |
| `T1-F1-Db1` | Tier 1b | TO | no difference | s20: no difference | g18: ahead | **SAME** | `9f4d2de8` |
| `T1-F1-Trbf` | Tier 1b | TO | behind (s0-9) / no difference (s10-19) | s20: behind (s0-9) / no difference (s10-19) | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-F1-Tpca` | Tier 1b | TO | no difference | s20: no difference | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-F1-Tpool` | Tier 1b | TO | behind | s20: behind | g18: behind | **SAME** | `9f4d2de8` |
| `T1-F1-Tbrbf` | Tier 1b | TO | no difference | s20: no difference | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-F1-Db025` | Tier 1b | TO | no difference | s20: no difference | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-F1-Upool` | Tier 1b | TO | behind | s20: behind | g18: behind | **SAME** | `9f4d2de8` |
| `T1-F1-T-trans` | Tier 1b | T (explicit sensitivity row) | s20: behind (s0-9) / no diff (s10-19); g18: no difference | s20: behind (s0-9 -0.0043) / no diff (s10-19 -0.0002); g18: no differe | **SAME** | `6eb5439f` |
| `T1-AUC-A` | Tier 1b | T | ahead | s20/g18: ahead | **SAME** | `6eb5439f` |
| `T1-AUC-Arbf` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-AUC-B1` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-AUC-B2` | Tier 1b | T | no difference (s0-9) / ahead (s10-19) | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-AUC-B3` | Tier 1b | T | s20: no difference; g18: no difference | s20: behind (s0-9 p_holm=0.0117) / no diff (s10-19); g18: no differenc | **CHANGED** | `6eb5439f` |
| `T1-AUC-Cpca` | Tier 1b | T | no difference | s20/g18: no difference | **SAME** | `6eb5439f` |
| `T1-AUC-Cpool` | Tier 1b | T | behind | s20/g18: behind | **SAME** | `6eb5439f` |
| `T1-AUC-Db1` | Tier 1b | TO | ahead (s0-9) / no difference (s10-19) | s20: ahead (s0-9) / no difference (s10-19) | g18: ahead | **SAME** | `9f4d2de8` |
| `T1-AUC-Trbf` | Tier 1b | TO | no difference | s20: no difference | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-AUC-Tpca` | Tier 1b | TO | no difference | s20: no difference | g18: no difference | **SAME** | `9f4d2de8` |
| `T1-AUC-Tpool` | Tier 1b | TO | behind | s20: behind | g18: behind | **SAME** | `9f4d2de8` |
| `T1-AUC-U025rbf` | Tier 1b | TO | ahead (20s) / no difference (each 10s) | s20: ahead (20s) / no difference (each 10s) | g18: no difference | **SAME** | `9f4d2de8` |
| `T1C-PIT1-unbal` | Tier 1c | T | descriptive | s20/g18: descriptive | **SAME** | `7a78152f` |
| `T1C-PIT2-lin` | Tier 1c | T | descriptive | s20/g18: descriptive | **SAME** | `7a78152f` |
| `T1C-EQ-11` | Tier 1c | MIXED (9 of 11 rows from T, 2 from TO: UCI & MNIST) | s20: equivalent (3/7/7 of 11); g18: equivalent | s20: equivalent (3/7/7 of 11); g18: equivalent (6/7/7 of 11) | **SAME** | `a772ac22` |
| `T1C-EQ-Cpca` | Tier 1c | MIXED (9 of 11 rows from T, 2 from TO: UCI & MNIST) | equivalent | equivalent (s20 within 0.01/0.02; g18 within 0.01/0.02) | **SAME** | `a772ac22` |
| `T1C-BC-sel` | Tier 1c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T1C-BC-agree` | Tier 1c | T | descriptive | s20/g18: behind | **SAME** | `6eb5439f` |
| `T1C-Tpool-q` | Tier 1c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T1C-Cells-tq` | Tier 1c | TO | descriptive | s20: descriptive | g18: no difference | **SAME** | `9f4d2de8` |
| `T1C-TQ-col` | Tier 1c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T1C-Edge-base` | Tier 1c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T1C-WG-Wrbf` | Tier 1c | TO | behind (s0-9) / no difference (s10-19) | s20: behind (s0-9) / no difference (s10-19) | g18: F1 ahead / AUC no d | **SAME** | `9f4d2de8` |
| `T1C-WG-DW` | Tier 1c | TO | no difference | s20: no difference | g18: DW-q ahead / DW-rbf no difference | **SAME** | `9f4d2de8` |
| `T1C-WG-Wpool` | Tier 1c | TO | behind | s20: behind | g18: behind | **SAME** | `9f4d2de8` |
| `T1C-WG-edge` | Tier 1c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T1C-Prep-AB` | Tier 1c | BOTH | descriptive | s20/g18: descriptive | **SAME** | `6eb5439f` |
| `T1C-Geo-g` | Tier 1c | T | descriptive | descriptive (s20 max 1.498, g18 max 1.477, <=1.50 holds) | **SAME** | `7cd5affc` |
| `T1C-CNOT-auc` | Tier 1c | TO | descriptive | s20: no difference | g18: no difference | **SAME** | `e3338950` |
| `T1C-SD-scale` | Tier 1c | T | descriptive | s20/g18: descriptive | **SAME** | `7a78152f` |
| `T1C-Half-rep` | Tier 1c | T | descriptive | s20/g18: PARTLY | **SAME** | `6eb5439f` |
| `T2A-r2-orig-to` | Tier 2a | TO | ahead | s20: ahead | g18: ahead | **SAME** | `9f4d2de8` |
| `T2A-r2-orig-tr` | Tier 2a | T | ahead | s20/g18: ahead | **SAME** | `a399b8e0` |
| `T2A-r2-rbf` | Tier 2a | T | ahead | s20/g18: ahead | **SAME** | `a399b8e0` |
| `T2A-r2-lin` | Tier 2a | T | ahead | s20/g18: ahead | **SAME** | `a399b8e0` |
| `T2A-b1-ctrl` | Tier 2a | T | no difference (no lead) | no lead (experiment-level negative control SAME; 1/18 adj12 contrast s | **SAME (negative control; 1/18 sub-contrast CHANGED)** | `a49f74aa` |
| `T2A-r2-byq-orig` | Tier 2a | T | descriptive | s20/g18: descriptive | **SAME** | `a399b8e0` |
| `T2B-widegrid` | Tier 2b | T | ahead | s20/g18: ahead | **SAME** | `a399b8e0` |
| `T2B-ctrl1` | Tier 2b | T | ahead | s20/g18: ahead | **SAME** | `a399b8e0` |
| `T2B-kridge-q` | Tier 2b | T | no difference | s20/g18: no difference / behind | **SAME** | `a399b8e0` |
| `T2B-mlp-last` | Tier 2b | T (with s20 & g18 TO stage-4 already printed beside it in 05_leads.tex rev & Table S6) | ahead (s20 3-stage T: +2.0/+1.3 pp, 62%/66%) | ahead (s20 M4 TO: +2.09/+1.25 pp, 62.9%/61.9%; g18 M4 TO: +1.68/+1.47  | **SAME** | `dc89c027` |
| `T2B-byq-after` | Tier 2b | T | ahead at q=16 / no diff at q=4 (RD) | ahead at q=16 (+4.67/+2.36 pp) / no diff at q=4 RD (+0.13 pp), MS q=4  | **SAME** | `dc89c027` |
| `T2-largeq` | Out-of-scope | T | ahead | NOT_RUN (Tier C) | **NO_TO_RUN (Tier C)** | `NONE` |
| `T2-r2-ins` | Out-of-scope | TO | behind (best classical) / no difference (RBF) | s20: behind (best classical) / no difference (RBF) | g18: NOT RUN | **SAME** | `9f4d2de8` |
| `T2-r2-find` | Out-of-scope | T | no diff vs RBF; behind best classical on 5/6 F1 (6/6 AUC) | no diff vs RBF (6/6 level); behind best classical on 5/6 F1 (6/6 AUC) | **SAME** | `9514eb08` |
| `T2C-conc-q` | Tier 2c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T2C-conc-loss` | Tier 2c | TO | behind (24/33) | s20: behind (24/33) | g18: behind | **SAME** | `9f4d2de8` |
| `T2C-rule-f1` | Tier 2c | TO | equivalent (12/33) / behind (4/33) / no difference (17/33) | s20: equivalent (12/33) / behind (4/33) / no difference (17/33) | g18: | **SAME** | `9f4d2de8` |
| `T2C-rule-mean` | Tier 2c | TO | behind | s20: behind | g18: behind | **SAME** | `9f4d2de8` |
| `T2C-rule-512` | Tier 2c | TO | no difference | s20: no difference | g18: behind (MS, RD) / not shown (ViT) | **SAME** | `9f4d2de8` |
| `T2C-rule-auc` | Tier 2c | TO | equivalent (30/33) | s20: equivalent (30/33) | g18: equivalent | **SAME** | `9f4d2de8` |
| `T2C-rule-20s` | Tier 2c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T2C-joint-f1` | Tier 2c | TO | equivalent (22/33) | s20: equivalent (22/33) | g18: equivalent (27/33) / lower (5/33) | **SAME** | `9f4d2de8` |
| `T2C-prep-diff` | Tier 2c | BOTH | descriptive | s20/g18: descriptive | **SAME** | `966587e2` |
| `T2C-prop-ratio` | Tier 2c | TO | descriptive | s20: descriptive | g18: descriptive | **SAME** | `9f4d2de8` |
| `T2C-prop-err` | Out-of-scope | TO | descriptive | s20: descriptive | g18: NOT RUN | **SAME** | `9f4d2de8` |
| `T2C-prop-clf` | Out-of-scope | TO | equivalent (33/33) | s20: equivalent (33/33) | g18: NOT RUN | **SAME** | `9f4d2de8` |
| `T3C-shots-4096` | Tier 3c | MIXED (<=64q TO; >64q T with TO noted) | equivalent | s20/g18: equivalent | **SAME** | `48614d30/ed8102b7` |
| `T3-noise-8q` | Out-of-scope | T | equivalent (within 0.02 F1/AUC); N2 F1/AUC no diff | N1 equivalent (within 0.02 F1/AUC); N2 F1 no diff; 2/52 test_auc MS vs | **CHANGED (2/52 AUC contrasts; headline N1/N2 F1 SAME)** | `18bfe346` |
| `T3-findings-1r` | Out-of-scope | T | no difference / inconclusive (0/54 ahead) | no difference / inconclusive (0/54 ahead; 0/324 changed) | **SAME** | `ef770154` |
| `OTH-chexpert` | External | T | no difference | no difference (0/16 Band A/B verdict changes) | **SAME** | `1538969f` |
| `OTH-openml` | External | TO | no difference | s20: no difference | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `OTH-mnist` | External | TO | no difference | s20: no difference | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `OTH-dyrk1a` | External | T | no advantage vs tuned RBF; 3/4 planted signals detected (FMNIST q=8 mi | no advantage vs tuned RBF; 4/4 planted signals detected (FMNIST q=8 +0 | **CHANGED (9/122 cells incl FMNIST q=8 planted & Reading 1 count 2->1)** | `bce4b6a5` |
| `OTH-9enc` | Secondary-20s | T | no difference (never ahead of RBF) | no difference vs RBF; 1/70 vs linear (vit32-in21k-cls q=8) CHANGED to  | **CHANGED (1/70 vs linear; never ahead of RBF holds)** | `b3c0cff9` |
| `OTH-5lab` | Secondary-20s | T | no difference | no difference (0 level1/level2 verdict changes) | **SAME** | `8674c726` |
| `OTH-enc8` | Secondary-20s | MIXED (E0 & E4 use T; E0t..E7 train-only with test-angle clipping) | no difference (no advantage over E0/baselines) | no advantage (0 ahead); 4/640 mimic/medsiglip q=4 vs_E0 (E2,E3,E5,E7)  | **CHANGED (4/640 cell contrasts; pooled/lead verdicts SAME)** | `f5dc503f` |
| `LD-fresh7` | Pool-Fresh | T | ahead | NOT_RUN (Tier C) | **NO_TO_RUN (Tier C)** | `NONE` |
| `LD-census` | Meta-Census | MIXED (census across all 89,288 stored contrasts, both T and TO folders) | descriptive | descriptive (meta-census out of scope to rerun) | **NOT_APPLICABLE** | `551f4be2` |
| `LD-smallN-2` | Pool-Fresh | T (source primary; TO secondary already exists in same folder) | Cells 1,3 ahead (replicated); Cell 12 (DYRK1A q=64) not replicated (+0 | Cells 1,3 ahead (+0.0440, +0.0217); Cell 12 (DYRK1A q=64) CHANGED to r | **CHANGED (Cell 12 DYRK1A q=64 not replicated -> replicated)** | `551f4be2` |
| `ABL-kta` | Ablations | T | no difference (0/40 Holm, 1/40 raw ahead) | no difference (0/40 Holm, 0/40 raw ahead; 5/40 raw changed) | **CHANGED (5/40 raw cells; 40/40 Holm SAME)** | `1bbdaa15` |
| `ABL-sel36` | Ablations | T | no difference (0 ahead of classical) | no difference (0 ahead of classical; 14/180 Holm changed, 90/90 seed-m | **CHANGED (14/180 Holm cells; 0 primary verdict changes)** | `0d176ebe` |
| `ABL-reopen` | Ablations | T | no difference (dense below baselines) | no difference (dense below baselines; 0 group changes, 2/126 cell flip | **CHANGED (2/126 cells; 5/5 groups SAME)** | `7e298689` |
| `ABL-dme` | Ablations | T | no difference | no difference (0/228 changed) | **SAME** | `7e298689` |
| `ABL-train-cal` | Ablations | T | no difference (t07c 14 tied, 2 behind fid_q64; t07d Stage B Reading 3  | no difference (t07c 0/14/0; t07d Stage A not_grid_artefact & Stage B R | **CHANGED (t07c fid_q64 not_run; t07d 10/176 fid boundary shifts; headline Stage A/B Reading 3 & 0 ahead SAME)** | `63646f75/a91e81a8` |
| `ABL-eq24` | Ablations | T (with full 240-unit TO rerun M22b in same folder) | equivalent | s20/g18: NOT RUN | **SAME** | `NONE` |
| `ABL-hyb8` | Ablations | T (with full 240-unit TO rerun M22b in same folder) | no difference | s20/g18: NOT RUN | **SAME** | `NONE` |
| `ABL-mkl4` | Ablations | T | no difference (no learned-weight gain) | no difference (no learned-weight gain; 1 primary cell vs rbf_cv tied - | **CHANGED (1/12 primary cell; reading SAME)** | `3e0fcd32` |
| `ABL-bw24` | Ablations | T | no difference (23 no diff, 1 behind) | no difference (0 ahead, 1 primary cell fid_ard vs rbf_ard RD q8 tied - | **CHANGED (1/24 primary cell; reading SAME)** | `3e0fcd32` |
| `ABL-pls6` | Ablations | T | ahead vs tuned RBF (5/6 AUC); 0/6 exceed best classical | O1/O2 rule outcomes 6/6 SAME; 0/6 PLS exceed best classical; 4/96 prim | **CHANGED (10/96 4-class cell flips; 6/6 rule outcomes SAME)** | `037179ed` |
| `SCL-pool-lc` | Pool-Scale | TO | equivalent | s20: equivalent | g18: equivalent | **SAME** | `9f4d2de8` |
| `SCL-full-emb` | Pool-Scale | TO | equivalent | s20: equivalent | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `SCL-s7-s9` | Pool-Scale | TO | descriptive | s20: descriptive | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `SCL-coreset-16k` | Addendum A | TO | descriptive | s20: descriptive | g18: equivalent | **SAME** | `9f4d2de8` |
| `SCL-echo` | External | TO | equivalent (33/40) | s20: equivalent (33/40) | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `SCL-sim-cutn` | Simulator | TO (prop_check) / NONE (simulator cross-check & timing) | descriptive | s20: descriptive | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `SCL-sim-exact` | Simulator | TO (prop_check) / NONE (simulator cross-check & timing) | descriptive | s20: descriptive | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `SCL-prop-math` | Theory | TO (prop_check) / NONE (simulator cross-check & timing) | descriptive | s20: descriptive | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `SH-12cells-to` | Tier 3c | TO | equivalent (12/12) | s20: equivalent (12/12) | g18: equivalent | **SAME** | `9f4d2de8` |
| `SH-10cells-lq` | Addendum E | T (with TO 8/10 noted in 08_shots.tex L27) | equivalent (9/10 at 4,096) | equivalent (8/10 at 4,096) | **CHANGED (9/10 -> 8/10 at 4,096)** | `155c0fee` |
| `SH-64q-zero` | Tier 3c | T | descriptive | s20/g18: descriptive | **SAME** | `48614d30` |
| `SH-noise-v3` | Noise | T | equivalent (6/6) | equivalent (6/6, 0/348 changed) | **SAME** | `f36da17e` |
| `INT-age-auc` | Pool-Interp | TO | behind | s20: behind | g18: NOT APPLICABLE | **SAME** | `9f4d2de8` |
| `INT-s8-retune` | Addendum C | TO | descriptive | s20: HOLDS (14/14) | g18: HOLDS (14/14) | **SAME** | `e3338950` |
| `PRV-legacy` | Provenance | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
| `PRV-pool-cert` | Step 0 | NONE | descriptive | descriptive | **NOT_APPLICABLE** | `NONE` |
