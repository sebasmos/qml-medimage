# Pure Quantum SVM Grid Launcher (Gender)

Submits pure quantum SVM (baseline) experiments over a **qubits** grid for any embedding folder.
Predicts **gender** (M/F) instead of insurance type. Uses parquet and pkl files.
One command = one full grid. All parameters are explicit.

## Usage

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir <PATH_TO_FOLDER_WITH_PARQUETS> \
  --label <NAME> \
  --files "<file1.parquet,file2.parquet,...>" \
  --qubits "2,4,8,16"
```

Add `--dry-run` to preview without submitting.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *required* | Folder containing parquet files |
| `--label` | *required* | Identifies the embedding (e.g. `medsiglip-448`) |
| `--files` | *required* | Comma-separated parquet filenames to process |
| `--qubits` | `2,4,8,16` | Comma-separated qubit counts |
| `--mem` | `200G` | Memory per job |
| `--skip` | | Combos to skip, e.g. `"q2,q4"` |
| `--partition` | (from worker) | Override SBATCH partition |
| `--gres` | (from worker) | Override GPU type |
| `--results-base` | `results-gender-QSVM` | Base output directory |
| `--dry-run` | | Preview without submitting |

## Output structure

```
results-gender-QSVM/{label}/q{N}/{data_type}/
```

## Logs

```
slurm/1-qsvm-grid-gender/logs/{label}/q{N}/
```

## Reproduce: All embeddings (10 models x 4 qubits x 3 data types = 120 runs)

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448 \
  --files "data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet,data_type11_n2371_seed0_medsiglip_448.parquet" \
  --qubits "2,4,8,16"

# RAD-DINO
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds/seed_0 \
  --label rad-dino \
  --files "data_type5_n1998_seed0_rad_dino.parquet,data_type9_n2370_seed0_rad_dino.parquet,data_type11_n2370_seed0_rad_dino.parquet" \
  --qubits "2,4,8,16"

# ViT-Base Patch16-224 CLS
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet" \
  --qubits "2,4,8,16"

# ViT-Base Patch16-224 GAP
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-gap \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet" \
  --qubits "2,4,8,16"

# ViT-Base Patch32-224 CLS
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet" \
  --qubits "2,4,8,16"

# ViT-Base Patch32-224 GAP
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet" \
  --qubits "2,4,8,16"

# MedCLIP PCA-100
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-100 \
  --label medclip-pca-100 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16"

# MedCLIP PCA-500
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-500 \
  --label medclip-pca-500 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16"

# MedCLIP PCA-1000
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1000 \
  --label medclip-pca-1000 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16"

# MedCLIP PCA-1999
bash slurm/1-qsvm-grid-gender/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999 \
  --label medclip-pca-1999 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16"
```

## Experiment Status (last updated: 2026-03-18)

Grid: 4 qubits (2, 4, 8, 16) x 3 data types (5, 9, 11) = 12 runs per model.
Total: 10 models x 12 = 120 runs.
Output: `results-gender-QSVM/`

| Model | Status | On Disk | Notes |
|-------|:------:|:-------:|-------|
| medclip-pca-100 | [ ] | 0/12 | uses .pkl files |
| medclip-pca-500 | [ ] | 0/12 | uses .pkl files |
| medclip-pca-1000 | [ ] | 0/12 | uses .pkl files |
| medclip-pca-1999 | [ ] | 0/12 | uses .pkl files |
| medsiglip-448 | [ ] | 0/12 | |
| rad-dino | [ ] | 0/12 | data under 20-seeds/seed_0/ |
| vit-patch16-cls | [ ] | 0/12 | |
| vit-patch16-gap | [ ] | 0/12 | |
| vit-patch32-cls | [ ] | 0/12 | |
| vit-patch32-gap | [ ] | 0/12 | |

### Status key

- `[X]` = done, results verified on disk
- `[R]` = running / submitted
- `[ ]` = not started
- `[!]` = failed / needs rerun
