# Exact Reproduction of Stored Results on the 20 Original Subsets and Forensic Audits: Summary

## 1. Headline Ledger Reproduction Summary (`ledger_20_original_reproduced.csv`)

- Total paper ledger rows audited: **121**
- Stored 20-subset rows reproduced and verified **`equal`**: **100 / 100** (`0` rows `not equal`)
- Non-20-subset rows marked **`NOT APPLICABLE`** (CheXpert, MIMIC-IV-ECHO, OpenML, MNIST/Fashion-MNIST, DYRK1A, pool learning curves, fresh-patient draws, simulator/theory checks, Step 0 provenance): **21**

## 2. Arm 1: Refit of the 10 Band C Tuned Classical Candidates on the 20 Original Subsets (`band_c_candidates_20subsets.csv`, `wpool_refit_20subsets.csv`)

Resolves Item B (`CAV-05`, `supp_bands.tex:167`: "The ten tuned classical candidates were not refitted") on the 20 original subsets (`seeds 0..19`, `medsiglip-v2`, `rad-dino`, `vit-b32-timm`, both `train_only` and `transductive`):

| Seeds Set | Prep | Metric | Family | Mean First | Mean Second | Mean Delta | 90% CI | Sign-Flip p | Verdict | Stored Widegrid Delta | Diff vs Stored |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `s0_9` | `train_only` | `f1` | `W-pool_refit10_base` | 0.5242 | 0.5630 | -0.0389 | [-0.0491, -0.0290] | 0.0020 | behind | -0.038907 | 5.4e-05 |
| `s0_9` | `train_only` | `f1` | `W-pool_refit10_wide` | 0.5242 | 0.5625 | -0.0384 | [-0.0470, -0.0294] | 0.0020 | behind | -0.038907 | 0.000547 |
| `s0_9` | `train_only` | `f1` | `T-pool_refit10_base` | 0.5240 | 0.5630 | -0.0390 | [-0.0492, -0.0293] | 0.0020 | behind |  |  |
| `s0_9` | `train_only` | `f1` | `U-pool_refit10_base` | 0.5219 | 0.5630 | -0.0411 | [-0.0508, -0.0319] | 0.0020 | behind |  |  |
| `s0_9` | `train_only` | `f1` | `T-pca_refit5_base` | 0.5240 | 0.5263 | -0.0023 | [-0.0035, -0.0012] | 0.0137 | behind |  |  |
| `s0_9` | `train_only` | `f1` | `C-pca_refit5_base` | 0.5219 | 0.5263 | -0.0044 | [-0.0080, -0.0007] | 0.0840 | no difference |  |  |
| `s0_9` | `train_only` | `f1` | `W-rbf` | 0.5242 | 0.5276 | -0.0035 | [-0.0047, -0.0022] | 0.0078 | behind | -0.003477 | -0.0 |
| `s10_19` | `train_only` | `f1` | `W-pool_refit10_base` | 0.5347 | 0.5654 | -0.0308 | [-0.0372, -0.0247] | 0.0020 | behind | -0.030785 | -3e-06 |
| `s10_19` | `train_only` | `f1` | `W-pool_refit10_wide` | 0.5347 | 0.5745 | -0.0399 | [-0.0472, -0.0321] | 0.0020 | behind | -0.030785 | -0.009082 |
| `s10_19` | `train_only` | `f1` | `T-pool_refit10_base` | 0.5348 | 0.5654 | -0.0306 | [-0.0372, -0.0244] | 0.0020 | behind |  |  |
| `s10_19` | `train_only` | `f1` | `U-pool_refit10_base` | 0.5319 | 0.5654 | -0.0335 | [-0.0420, -0.0252] | 0.0039 | behind |  |  |
| `s10_19` | `train_only` | `f1` | `T-pca_refit5_base` | 0.5348 | 0.5344 | +0.0004 | [-0.0028, +0.0032] | 0.8398 | no difference |  |  |
| `s10_19` | `train_only` | `f1` | `C-pca_refit5_base` | 0.5319 | 0.5344 | -0.0025 | [-0.0050, +0.0002] | 0.1582 | no difference |  |  |
| `s10_19` | `train_only` | `f1` | `W-rbf` | 0.5347 | 0.5346 | +0.0000 | [-0.0030, +0.0022] | 1.0000 | no difference | 3e-06 | -0.0 |
| `s0_19` | `train_only` | `f1` | `W-pool_refit10_base` | 0.5294 | 0.5642 | -0.0348 | [-0.0408, -0.0290] | 0.0000 | behind |  |  |
| `s0_19` | `train_only` | `f1` | `W-pool_refit10_wide` | 0.5294 | 0.5685 | -0.0391 | [-0.0447, -0.0334] | 0.0000 | behind |  |  |
| `s0_19` | `train_only` | `f1` | `T-pool_refit10_base` | 0.5294 | 0.5642 | -0.0348 | [-0.0408, -0.0290] | 0.0000 | behind |  |  |
| `s0_19` | `train_only` | `f1` | `U-pool_refit10_base` | 0.5269 | 0.5642 | -0.0373 | [-0.0436, -0.0308] | 0.0000 | behind |  |  |
| `s0_19` | `train_only` | `f1` | `T-pca_refit5_base` | 0.5294 | 0.5304 | -0.0010 | [-0.0027, +0.0006] | 0.3644 | no difference |  |  |
| `s0_19` | `train_only` | `f1` | `C-pca_refit5_base` | 0.5269 | 0.5304 | -0.0035 | [-0.0056, -0.0012] | 0.0221 | behind |  |  |
| `s0_19` | `train_only` | `f1` | `W-rbf` | 0.5294 | 0.5311 | -0.0017 | [-0.0035, -0.0002] | 0.0921 | no difference |  |  |
| `s0_9` | `transductive` | `f1` | `W-pool_refit10_base` | 0.5255 | 0.5628 | -0.0374 | [-0.0474, -0.0277] | 0.0020 | behind | -0.037166 | -0.000185 |
| `s0_9` | `transductive` | `f1` | `W-pool_refit10_wide` | 0.5255 | 0.5628 | -0.0373 | [-0.0459, -0.0286] | 0.0020 | behind | -0.037166 | -0.000174 |
| `s0_9` | `transductive` | `f1` | `T-pool_refit10_base` | 0.5253 | 0.5628 | -0.0376 | [-0.0472, -0.0284] | 0.0020 | behind |  |  |
| `s0_9` | `transductive` | `f1` | `U-pool_refit10_base` | 0.5225 | 0.5628 | -0.0404 | [-0.0500, -0.0310] | 0.0020 | behind |  |  |
| `s0_9` | `transductive` | `f1` | `T-pca_refit5_base` | 0.5253 | 0.5264 | -0.0011 | [-0.0028, +0.0005] | 0.3027 | no difference |  |  |
| `s0_9` | `transductive` | `f1` | `C-pca_refit5_base` | 0.5225 | 0.5264 | -0.0039 | [-0.0071, -0.0006] | 0.0801 | no difference |  |  |
| `s0_9` | `transductive` | `f1` | `W-rbf` | 0.5255 | 0.5273 | -0.0018 | [-0.0032, -0.0003] | 0.0957 | no difference | -0.001797 | -0.0 |
| `s10_19` | `transductive` | `f1` | `W-pool_refit10_base` | 0.5347 | 0.5656 | -0.0309 | [-0.0375, -0.0244] | 0.0020 | behind | -0.030935 | 6.5e-05 |
| `s10_19` | `transductive` | `f1` | `W-pool_refit10_wide` | 0.5347 | 0.5746 | -0.0399 | [-0.0473, -0.0321] | 0.0020 | behind | -0.030935 | -0.008955 |
| `s10_19` | `transductive` | `f1` | `T-pool_refit10_base` | 0.5347 | 0.5656 | -0.0309 | [-0.0376, -0.0245] | 0.0020 | behind |  |  |
| `s10_19` | `transductive` | `f1` | `U-pool_refit10_base` | 0.5319 | 0.5656 | -0.0337 | [-0.0421, -0.0254] | 0.0039 | behind |  |  |
| `s10_19` | `transductive` | `f1` | `T-pca_refit5_base` | 0.5347 | 0.5346 | +0.0001 | [-0.0029, +0.0028] | 0.9531 | no difference |  |  |
| `s10_19` | `transductive` | `f1` | `C-pca_refit5_base` | 0.5319 | 0.5346 | -0.0026 | [-0.0052, +0.0001] | 0.1484 | no difference |  |  |
| `s10_19` | `transductive` | `f1` | `W-rbf` | 0.5347 | 0.5348 | -0.0001 | [-0.0030, +0.0023] | 0.9688 | no difference | -8.6e-05 | -0.0 |
| `s0_19` | `transductive` | `f1` | `W-pool_refit10_base` | 0.5301 | 0.5642 | -0.0341 | [-0.0401, -0.0285] | 0.0000 | behind |  |  |
| `s0_19` | `transductive` | `f1` | `W-pool_refit10_wide` | 0.5301 | 0.5687 | -0.0386 | [-0.0441, -0.0330] | 0.0000 | behind |  |  |
| `s0_19` | `transductive` | `f1` | `T-pool_refit10_base` | 0.5300 | 0.5642 | -0.0343 | [-0.0401, -0.0287] | 0.0000 | behind |  |  |
| `s0_19` | `transductive` | `f1` | `U-pool_refit10_base` | 0.5272 | 0.5642 | -0.0370 | [-0.0432, -0.0305] | 0.0000 | behind |  |  |
| `s0_19` | `transductive` | `f1` | `T-pca_refit5_base` | 0.5300 | 0.5305 | -0.0005 | [-0.0022, +0.0011] | 0.6276 | no difference |  |  |
| `s0_19` | `transductive` | `f1` | `C-pca_refit5_base` | 0.5272 | 0.5305 | -0.0033 | [-0.0053, -0.0011] | 0.0214 | behind |  |  |
| `s0_19` | `transductive` | `f1` | `W-rbf` | 0.5301 | 0.5311 | -0.0009 | [-0.0026, +0.0005] | 0.3479 | no difference |  |  |

## 3. Arm 2: Multi-Strategy Coreset Comparison Across Data Types 5, 9, and 11 (`coreset_strategies_5_9_11_summary.csv`)

Comparison across all three coreset selection strategies (`data_type5` PathologyStratifiedClean, `data_type9` GradMatch, `data_type11` Uncertainty) over `seeds 0..19` (`q in {4, 8, 16}`, 3 clean encoders `medsiglip-v2`, `rad-dino`, `vit-b32-timm`, `train_only` F1):

| Data Type | Strategy | Seeds Set | Family | Mean First | Mean Second | Mean Delta | 90% CI | Sign-Flip p | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `5` | `PathologyStratifiedClean` | `s0_19` | `A` | 0.2882 | 0.1308 | +0.1574 | [+0.1361, +0.1778] | 0.0000 | ahead |
| `5` | `PathologyStratifiedClean` | `s0_19` | `A-rbf` | 0.2882 | 0.3142 | -0.0260 | [-0.0341, -0.0183] | 0.0001 | behind |
| `5` | `PathologyStratifiedClean` | `s0_19` | `B1` | 0.5476 | 0.5523 | -0.0047 | [-0.0072, -0.0020] | 0.0101 | behind |
| `5` | `PathologyStratifiedClean` | `s0_19` | `B2` | 0.5476 | 0.5481 | -0.0005 | [-0.0024, +0.0015] | 0.7063 | no difference |
| `5` | `PathologyStratifiedClean` | `s0_19` | `B3` | 0.5476 | 0.5516 | -0.0040 | [-0.0057, -0.0022] | 0.0024 | behind |
| `5` | `PathologyStratifiedClean` | `s0_19` | `B4` | 0.5502 | 0.5523 | -0.0021 | [-0.0046, +0.0003] | 0.1917 | no difference |
| `5` | `PathologyStratifiedClean` | `s0_19` | `B5` | 0.5502 | 0.5481 | +0.0021 | [-0.0010, +0.0054] | 0.2851 | no difference |
| `5` | `PathologyStratifiedClean` | `s0_19` | `B6` | 0.5502 | 0.5516 | -0.0014 | [-0.0034, +0.0007] | 0.2992 | no difference |
| `5` | `PathologyStratifiedClean` | `s0_19` | `P1_trace_vs_raw_unbal` | 0.4123 | 0.2882 | +0.1241 | [+0.1146, +0.1340] | 0.0000 | ahead |
| `9` | `GradMatch` | `s0_19` | `A` | 0.2510 | 0.0543 | +0.1967 | [+0.1782, +0.2143] | 0.0000 | ahead |
| `9` | `GradMatch` | `s0_19` | `A-rbf` | 0.2510 | 0.2707 | -0.0197 | [-0.0258, -0.0144] | 0.0000 | behind |
| `9` | `GradMatch` | `s0_19` | `B1` | 0.5291 | 0.5353 | -0.0061 | [-0.0102, -0.0021] | 0.0193 | behind |
| `9` | `GradMatch` | `s0_19` | `B2` | 0.5291 | 0.5302 | -0.0011 | [-0.0033, +0.0011] | 0.4281 | no difference |
| `9` | `GradMatch` | `s0_19` | `B3` | 0.5291 | 0.5356 | -0.0064 | [-0.0099, -0.0028] | 0.0091 | behind |
| `9` | `GradMatch` | `s0_19` | `B4` | 0.5343 | 0.5353 | -0.0010 | [-0.0028, +0.0010] | 0.3910 | no difference |
| `9` | `GradMatch` | `s0_19` | `B5` | 0.5343 | 0.5302 | +0.0041 | [+0.0015, +0.0069] | 0.0273 | ahead |
| `9` | `GradMatch` | `s0_19` | `B6` | 0.5343 | 0.5356 | -0.0013 | [-0.0037, +0.0012] | 0.4156 | no difference |
| `9` | `GradMatch` | `s0_19` | `P1_trace_vs_raw_unbal` | 0.3650 | 0.2510 | +0.1140 | [+0.1061, +0.1225] | 0.0000 | ahead |
| `11` | `Uncertainty` | `s0_19` | `A` | 0.2523 | 0.0632 | +0.1891 | [+0.1760, +0.2024] | 0.0000 | ahead |
| `11` | `Uncertainty` | `s0_19` | `A-rbf` | 0.2523 | 0.2740 | -0.0216 | [-0.0267, -0.0165] | 0.0000 | behind |
| `11` | `Uncertainty` | `s0_19` | `B1` | 0.5305 | 0.5310 | -0.0005 | [-0.0041, +0.0035] | 0.8370 | no difference |
| `11` | `Uncertainty` | `s0_19` | `B2` | 0.5305 | 0.5308 | -0.0002 | [-0.0020, +0.0014] | 0.8321 | no difference |
| `11` | `Uncertainty` | `s0_19` | `B3` | 0.5305 | 0.5337 | -0.0031 | [-0.0062, +0.0001] | 0.1350 | no difference |
| `11` | `Uncertainty` | `s0_19` | `B4` | 0.5300 | 0.5310 | -0.0010 | [-0.0030, +0.0012] | 0.4637 | no difference |
| `11` | `Uncertainty` | `s0_19` | `B5` | 0.5300 | 0.5308 | -0.0007 | [-0.0035, +0.0022] | 0.6826 | no difference |
| `11` | `Uncertainty` | `s0_19` | `B6` | 0.5300 | 0.5337 | -0.0036 | [-0.0067, -0.0005] | 0.0767 | no difference |
| `11` | `Uncertainty` | `s0_19` | `P1_trace_vs_raw_unbal` | 0.3751 | 0.2523 | +0.1227 | [+0.1113, +0.1338] | 0.0000 | ahead |

## 4. Forensic Audit 1: 30 Oct Cluster Embedding Copies (`forensic_audit_30oct_copies.csv`)

- **Script and commit**: `scripts/patch_insurance_labels.py` (committed `2026-04-02 08:16:12 -0400` in `6d147bbff53828cd286efe03ac55e0a1da9404c5`), executed on ORCD on **30 Oct 2026 between `17:21:39` and `17:22:47 -0400`** across 171 `seed_1..19` parquet files (`57` in `medsiglip-448-embeddings` + `114` in `vit-base-patch32-224-embeddings`).
- **Root cause of 1 to 3 dropped rows in 46 of 114 ViT-B/32 files**: `build_mapping` builds the `dicom_id -> (insurance, new_insurance_type)` dictionary exclusively from `rad-dino-embeddings/20-seeds/seed_0..19/*.parquet` plus `seed_0` (`42,840` unique `dicom_id`s). Across `seeds 1..19`, `28` image-seed rows in `23` `(seed, data_type)` pairs were absent from `rad-dino-embeddings` and `seed_0`, so `mapping.get(did)` returned `None` (`keep_mask = False`) and `df = df[keep_mask].reset_index(drop=True)` dropped them in place (`23 x 2 = 46` ViT-B/32 `{cls, gap}` files, `56` dropped rows total; `23` of `57` MedSigLIP files, `28` dropped rows total). Direct replay against the raw Hugging Face files in `work/hf_upload_2026-11-25/hf_copy` matches **`114/114` ViT-B/32 files and `57/57` MedSigLIP files (100.0%)** in exact row list and row order.

## 5. Forensic Audit 2 & Type 5 Regeneration Check (`forensic_audit_chexpert_echo_paths.csv`, `type5_regeneration_audit.csv`)

- **CheXpert and MIMIC-IV-ECHO paths**: **19 / 20** canonical paths confirmed present on ORCD disk (100% of CheXpert and MIMIC-IV-ECHO embedding and cohort paths; 1 legacy MIMIC-CXR label path absent) with exact byte sizes and timestamps recorded in `forensic_audit_chexpert_echo_paths.csv`.
- **Type 5 (`PathologyStratifiedClean`, `random_state` 43 to 62) regeneration check**: `100.00%` of the patients (`27,429 / 27,429` unique patients across seeds 0 to 19) are present in the `49,212` patients of `work/s5_scale/orig_meta.csv`, while `57.13%` (`15,669 / 27,429`) of the `dicom_id`s match `orig_meta.csv` because `orig_meta.csv` came from a different one-image-per-patient draw for multi-image patients and lacks the 14 separate CheXpert columns of `verified_dicom_updatedlabel_wide_processed.csv` (which, together with `verified_dicom_clincalinfo.csv`, is not stored on ORCD).
