# VQC Grid Launcher (Gender)

Submits Variational Quantum Classifier experiments over a **pca_features x reps** grid for any embedding folder.
Predicts **gender** (M/F) instead of insurance type. Uses parquet and pkl files.
One command = one full grid. All parameters are explicit.

## Usage

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir <PATH_TO_FOLDER_WITH_PARQUETS> \
  --label <NAME> \
  --files "<file1.parquet,file2.parquet,...>" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"
```

Add `--dry-run` to preview without submitting.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *required* | Folder containing parquet files |
| `--label` | *required* | Identifies the embedding (e.g. `medsiglip-448`) |
| `--files` | *required* | Comma-separated parquet filenames to process |
| `--pca-features` | `8,16,32,64` | Comma-separated PCA component counts |
| `--reps` | `1,2,3` | Comma-separated ansatz repetition counts |
| `--maxiter` | `300` | COBYLA max iterations per batch |
| `--num-epochs` | `1` | Training epochs |
| `--num-batch` | `1` | Batches per epoch (1=full-batch) |
| `--mem` | `64G` | Memory per job |
| `--partition` | (from worker) | Override SBATCH partition |
| `--skip` | | Combos to skip, e.g. `"pca8/reps1,pca16/reps2"` |
| `--dry-run` | | Preview without submitting |

## Output structure

```
results-gender/{label}/pca{N}/reps{R}/{data_type}/

results-gender/
├── medsiglip-448/pca8/reps1/data_type5/
├── medsiglip-448/pca16/reps2/data_type9/
├── rad-dino/pca32/reps3/data_type11/
├── vit-patch16-cls/pca64/reps1/data_type5/
└── vit-patch32-gap/pca16/reps2/data_type9/
```

## Logs

```
slurm/vqc-model-gender/logs/{label}/pca{N}-reps{R}/
```

## Monitor

```bash
squeue -u sebasmos
```

## Reproduce: All embeddings (10 models x 4 pca x 3 reps x 3 data types = 360 runs)

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448 (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448 \
  --files "data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet,data_type11_n2371_seed0_medsiglip_448.parquet" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# RAD-DINO (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds/seed_0 \
  --label rad-dino \
  --files "data_type5_n1998_seed0_rad_dino.parquet,data_type9_n2370_seed0_rad_dino.parquet,data_type11_n2370_seed0_rad_dino.parquet" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# ViT-Base Patch16-224 CLS (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# ViT-Base Patch16-224 GAP (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-gap \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# ViT-Base Patch32-224 CLS (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# ViT-Base Patch32-224 GAP (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# MedCLIP PCA-100 (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-100 \
  --label medclip-pca-100 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# MedCLIP PCA-500 (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-500 \
  --label medclip-pca-500 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# MedCLIP PCA-1000 (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1000 \
  --label medclip-pca-1000 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"

# MedCLIP PCA-1999 (36 runs)
bash slurm/vqc-model-gender/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999 \
  --label medclip-pca-1999 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3"
```

## Experiment Status (last updated: 2026-03-23)

CPU-only (no GPU). 64G RAM, 8 CPUs, mit_normal partition. Ansatz: RealAmplitudes, maxiter=300.
Grid: 4 PCA features (8, 16, 32, 64) x 3 reps (1, 2, 3) x 3 data types (5, 9, 11) = 36 runs per model.
Total: 10 models x 36 = 360 runs.

| Model | Status | On Disk | Notes |
|-------|:------:|:-------:|-------|
| medclip-pca-100 | [X] | 36/36 | complete (pca16/reps1/data_type9 resubmit completed) |
| medclip-pca-500 | [X] | 36/36 | complete |
| medclip-pca-1000 | [X] | 36/36 | complete |
| medclip-pca-1999 | [X] | 36/36 | complete |
| medsiglip-448 | [X] | 36/36 | complete |
| rad-dino | [X] | 36/36 | complete |
| vit-patch16-cls | [X] | 36/36 | complete |
| vit-patch16-gap | [X] | 36/36 | complete |
| vit-patch32-cls | [X] | 36/36 | complete |
| vit-patch32-gap | [X] | 36/36 | complete |

### Status key

- `[X]` = done, results verified on disk
- `[R]` = running / submitted
- `[ ]` = not started
- `[!]` = failed / needs rerun
