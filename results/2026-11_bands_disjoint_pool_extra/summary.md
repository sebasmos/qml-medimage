# Section 4 and Table 1 extra analyses on 18 patient-disjoint pool subsets (post hoc summary)

Encoders included: medsiglip-v2, rad-dino, vit-b32-timm (`primary_encoder_set = 3enc`). Total production units loaded from `parts/`: 1188.
Partition check: 42837 unique patients, 18 subsets of 2370 (`42660` assigned, `177` unused), max pairwise overlap = `0`. Pre-registered 9-vs-9 split-half (`SPLIT_HALF_SEED = 20261126`): Half A = `[3, 6, 8, 10, 12, 13, 15, 16, 17]`, Half B = `[0, 1, 2, 4, 5, 7, 9, 11, 14]`.

## 1. Two pipeline pitfalls (`train_only`)

- Pitfall 1 (MedSigLIP v2, mean over 11 q): trace-normalised train / raw test unweighted QSVM test F1 = `0.4807`, train F1 = `0.0000`; raw kernels unweighted QSVM test F1 = `0.3167`, train F1 = `0.3703`.
- Pitfall 2 (`3enc`, all fits): unweighted linear SVM predicts no positive case in `75.4%` of fits, mean F1 = `0.0930`; class-weighted linear SVM mean F1 = `0.5365`.

## 2. Wide-grid and equal-grid T-rbf (`3enc`, `train_only`, test F1, full 18 subsets)

| holm_group | family | mean_first | mean_second | mean_delta | boot_lo90 | boot_hi90 | p_signflip_two_sided | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Wide_head | W-rbf | 0.5395 | 0.5380 | +0.0015 | +0.0007 | +0.0023 | 0.0085 | 0.0255 | ahead |
| Wide_head | DW-q | 0.5395 | 0.5386 | +0.0009 | +0.0004 | +0.0014 | 0.0132 | 0.0264 | ahead |
| Wide_head | DW-rbf | 0.5380 | 0.5376 | +0.0004 | -0.0004 | +0.0012 | 0.4180 | 0.4180 | not separated |
| Wide_equalgrid | Tb-rbf | 0.5387 | 0.5376 | +0.0012 | -0.0001 | +0.0024 | 0.1693 | 0.1693 | not separated |
| Wide_equalgrid | Te-rbf | 0.5386 | 0.5372 | +0.0014 | +0.0004 | +0.0024 | 0.0339 | 0.0677 | not separated |
| Wide_equalgrid | W-eq42 | 0.5395 | 0.5380 | +0.0015 | +0.0007 | +0.0023 | 0.0101 | 0.0303 | ahead |
| Wide_sec | R-rbf | 0.5386 | 0.5376 | +0.0010 | +0.0001 | +0.0020 | 0.1074 | 0.1878 | not separated |
| Wide_sec | Wq-rep | 0.5395 | 0.5376 | +0.0019 | +0.0010 | +0.0029 | 0.0048 | 0.0241 | ahead |
| Wide_sec | U-rbfw | 0.5355 | 0.5380 | -0.0024 | -0.0046 | -0.0003 | 0.0939 | 0.1878 | not separated |
| Wide_sec | U025-rbfw | 0.5350 | 0.5380 | -0.0029 | -0.0052 | -0.0009 | 0.0474 | 0.1421 | not separated |
| Wide_sec | W-pool | 0.5395 | 0.5652 | -0.0257 | -0.0318 | -0.0197 | 0.0000 | 0.0002 | behind |
| Wide_sec | W-pca | 0.5395 | 0.5364 | +0.0031 | +0.0016 | +0.0045 | 0.0039 | 0.0236 | ahead |
| Wide_sec | DW-q-b1 | 0.5395 | 0.5355 | +0.0039 | +0.0020 | +0.0059 | 0.0061 | 0.0243 | ahead |

## 3. Kernel geometry g(RBF -> Q) at lambda = 0.01 N (`3enc`, `train_only`)

- Overall mean over cells: `1.2249`; largest cell mean: `1.4771` (`vit-b32-timm_q3`); largest single-subset value: `1.5782` (regularisation upper limit = `10.00`).

## 4. Entanglement / CNOT removal (`noCX - entangled`, `3enc`, `train_only`, test AUC, full 18 subsets)

| family | n_cells | mean_delta | min_cell_delta | max_cell_delta | boot_lo90 | boot_hi90 | p_signflip_two_sided | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|
| NoCX-s8auc-all | 33 | -0.0002 | -0.0032 | +0.0021 | -0.0006 | +0.0001 | 0.2615 | 0.6432 | not separated |
| NoCX-s8auc-q81216 | 9 | -0.0006 | -0.0013 | +0.0001 | -0.0013 | +0.0002 | 0.2144 | 0.6432 | not separated |
| NoCX-b1 | 33 | -0.0038 | -0.0110 | +0.0009 | -0.0045 | -0.0032 | 0.0000 | 0.0001 | behind |
| NoCX-b025 | 33 | +0.0009 | -0.0001 | +0.0026 | +0.0004 | +0.0014 | 0.0079 | 0.0318 | ahead |
| NoCX-rep | 33 | -0.0002 | -0.0035 | +0.0031 | -0.0006 | +0.0003 | 0.5832 | 0.6432 | not separated |

## 5. Equivalence summary (`3enc`, `train_only`, test F1)

- Combined 11-row paper table (6 disjoint MIMIC rows + 5 unchanged non-coreset rows), ties by t-TOST+union / signflip+subset: margin 0.01: 6/6 of 11, margin 0.02: 7/7 of 11, margin 0.03: 7/7 of 11, margin 0.05: 10/10 of 11.

## 6. Preprocessing Rule P (Bands A and B, `3enc`, full 18 subsets)

- F1: `7` of `7` family verdicts match (max abs shift `0.0002`).
- AUC: `7` of `7` family verdicts match (max abs shift `0.0024`).

## 7. Pre-registered 9-vs-9 split-half replication (`3enc`, `train_only`, test F1)

| band | families | R1_all | R2_all | replicates | verdicts_half_a | verdicts_half_b |
|---|---|---|---|---|---|---|
| BandA | A | True | True | True | ahead | ahead |
| BandB | B1 B2 B3 | True | True | True | not separated | not separated | not separated | not separated | not separated | not separated |
| BandB_all6 | B1 B2 B3 B4 B5 B6 | True | True | True | not separated | not separated | not separated | not separated | not separated | not separated | not separated | not separated | not separated | not separated | not separated | not separated |
| BandC | C-pooled | True | True | True | behind | behind |
| TunedQ_head | D-b1 T-rbf T-pool | True | False | False | ahead | not separated | behind | not separated | not separated | behind |
| Wide_head | W-rbf DW-q DW-rbf | True | False | False | ahead | not separated | not separated | not separated | not separated | not separated |
