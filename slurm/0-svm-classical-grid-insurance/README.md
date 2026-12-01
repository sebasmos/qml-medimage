# Classical SVM Grid Launcher (Insurance)

Submits classical SVM experiments over a **pca_components** grid for any embedding folder.
CPU-only: no GPU or MPI required.

## Table of Contents

1. [Options](#options)
2. [Output Structure](#output-structure)
3. [20-Seed Validation](#20-seed-validation)
4. [Monitor](#monitor)
5. [Reproducibility](#reproducibility)

---

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *required* | Root directory containing `seed_N/` subdirectories (or a flat directory) |
| `--label` | *required* | Identifies the run, used as output subdir (e.g. `medclip-pca-500`, `rad-dino-20seeds`) |
| `--files` | *required* | Comma-separated data type filters (e.g. `data_type5,data_type9,data_type11`) |
| `--pca-components` | `2,4,8,16` | Comma-separated PCA component counts |
| `--num-seeds` | `10` | Number of seeds to process per data type |
| `--results-base` | `results-insurance-all` | Output root directory |
| `--mem` | `250G` | Memory per job |
| `--skip` | | Combos to skip, e.g. `"pca2,pca4"` |
| `--partition` | | SLURM partition override |
| `--gres` | | GPU resource override (e.g. `gpu:h200:1`) |
| `--dry-run` | | Preview without submitting |

Add `--dry-run` to preview without submitting.

---

## Output Structure

```
results-insurance-all/{label}/pca{N}/{data_type}/seed_0/
results-insurance-all/{label}/pca{N}/{data_type}/seed_1/
...
results-insurance-all/{label}/pca{N}/{data_type}/global/   ← mean/std across seeds
```

Logs:
```
slurm/0-svm-classical-grid-insurance/logs/{label}/pca{N}/
```

---


## 20-Seed Validation

Uses the 20-seed dataset at `/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/`.
`--files` takes data type filter strings (not filenames). `--num-seeds` controls how many seeds to run (default 10, max 20).

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 20

# RAD-DINO
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings \
  --label rad-dino-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 20

# ViT-Base Patch32-224 CLS
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 20

# ViT-Base Patch32-224 GAP
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 20

# ViT-Base Patch16-224 CLS
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 20
```

---

## Monitor

```bash
squeue -u sebasmos
```

---

## Reproducibility

5 embeddings × 4 PCA components (2, 4, 8, 16) × 3 data types × 10 seeds = **600 runs**.
Partition: `mit_normal` (CPU). Run from `/orcd/pool/005/sebasmos/code/QML-MedImage`.

### 1. MedSigLIP-448

```bash
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds \
  --label medsiglip-448 \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 2. RAD-DINO

```bash
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds \
  --label rad-dino \
  --files "data_type5,data_type9,data_type11" \
  --pca-components "2,4,8,16" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 3. ViT-Base Patch32-224 (CLS token)

Both CLS and GAP embeddings live in the same directory. The filter `_cls` restricts each job to CLS files only.

```bash
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --pca-components "2,4,8,16" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 4. ViT-Base Patch32-224 (GAP token)

```bash
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-gap \
  --files "data_type5+gap_embedding,data_type9+gap_embedding,data_type11+gap_embedding" \
  --pca-components "2,4,8,16" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 5. ViT-Base Patch16-224 (CLS token)

```bash
bash slurm/0-svm-classical-grid-insurance/launch_svm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings/20-seeds \
  --label vit-patch16-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --pca-components "2,4,8,16" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```
