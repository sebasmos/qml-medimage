# Classical SVM Grid Launcher (Gender)

Submits classical SVM experiments over a **pca_components** grid for any embedding folder.
Predicts **gender** (M/F) instead of insurance type. Uses parquet and pkl files.
One command = one full grid. All parameters are explicit.

## Usage

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir <PATH_TO_FOLDER_WITH_PARQUETS> \
  --label <NAME> \
  --files "<file1.parquet,file2.parquet,...>" \
  --pca-components "2,4,8,16"
```

Add `--dry-run` to preview without submitting.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *required* | Folder containing parquet files |
| `--label` | *required* | Identifies the embedding (e.g. `medsiglip-448`) |
| `--files` | *required* | Comma-separated parquet filenames to process |
| `--pca-components` | `2,4,8,16` | Comma-separated PCA component counts |
| `--mem` | `250G` | Memory per job |
| `--skip` | | Combos to skip, e.g. `"pca2,pca4"` |
| `--dry-run` | | Preview without submitting |

## Output structure

```
classical-svm-gender/{label}/pca{N}/{data_type}/
```

## Logs

```
slurm/0-svm-classical-grid-gender/logs/{label}/pca{N}/
```

## Reproduce: All embeddings (10 models x 4 PCA x 3 data types = 120 runs)

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448 \
  --files "data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet,data_type11_n2371_seed0_medsiglip_448.parquet" \
  --pca-components "2,4,8,16"

# RAD-DINO
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds/seed_0 \
  --label rad-dino \
  --files "data_type5_n1998_seed0_rad_dino.parquet,data_type9_n2370_seed0_rad_dino.parquet,data_type11_n2370_seed0_rad_dino.parquet" \
  --pca-components "2,4,8,16"

# ViT-Base Patch16-224 CLS
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet" \
  --pca-components "2,4,8,16"

# ViT-Base Patch16-224 GAP
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-gap \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet" \
  --pca-components "2,4,8,16"

# ViT-Base Patch32-224 CLS
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet" \
  --pca-components "2,4,8,16"

# ViT-Base Patch32-224 GAP
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet" \
  --pca-components "2,4,8,16"

# MedCLIP PCA-100
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-100 \
  --label medclip-pca-100 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-components "2,4,8,16"

# MedCLIP PCA-500
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-500 \
  --label medclip-pca-500 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-components "2,4,8,16"

# MedCLIP PCA-1000
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1000 \
  --label medclip-pca-1000 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-components "2,4,8,16"

# MedCLIP PCA-1999
bash slurm/0-svm-classical-grid-gender/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999 \
  --label medclip-pca-1999 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --pca-components "2,4,8,16"
```

## Experiment Status (last updated: 2026-03-20)

CPU: mit_normal partition, 64G RAM, 8 CPUs (no GPU needed).
Grid: 4 PCA components (2, 4, 8, 16) x 3 data types (5, 9, 11) = 12 runs per model.
Total: 10 models x 12 = 120 runs.
Output: `classical-svm-gender/`

| Model | Status | On Disk | Notes |
|-------|:------:|:-------:|-------|
| medclip-pca-100 | [X] | 12/12 | complete |
| medclip-pca-500 | [X] | 12/12 | complete |
| medclip-pca-1000 | [X] | 12/12 | complete |
| medclip-pca-1999 | [X] | 12/12 | complete |
| medsiglip-448 | [X] | 12/12 | complete |
| rad-dino | [X] | 12/12 | complete |
| vit-patch16-cls | [X] | 12/12 | complete |
| vit-patch16-gap | [X] | 12/12 | complete |
| vit-patch32-cls | [X] | 12/12 | complete |
| vit-patch32-gap | [X] | 12/12 | complete |
