# VQC Grid Launcher (Insurance)

Submits Variational Quantum Classifier experiments over a **pca_features x reps** grid.
CPU-only (no GPU, no MPI). Uses Qiskit COBYLA optimizer.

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
| `--label` | *required* | Identifies the run, used as output subdir (e.g. `medclip-pca-1999`, `rad-dino-20seeds`) |
| `--files` | *required* | Comma-separated data type filters (e.g. `data_type5,data_type9,data_type11`) |
| `--pca-features` | `8,16,32,64` | Comma-separated PCA component counts |
| `--reps` | `1,2,3` | Comma-separated ansatz repetition counts |
| `--maxiter` | `300` | COBYLA max iterations per batch |
| `--num-epochs` | `1` | Training epochs |
| `--num-batch` | `1` | Batches per epoch (1 = full-batch) |
| `--num-seeds` | `10` | Number of seeds to process per data type |
| `--results-base` | `results-insurance-all` | Output root directory |
| `--mem` | `64G` | Memory per job |
| `--skip` | | Combos to skip, e.g. `"pca8/reps1,pca16/reps2"` |
| `--partition` | | SLURM partition override |
| `--gres` | | GPU resource override (not normally needed) |
| `--dry-run` | | Preview without submitting |

Add `--dry-run` to preview without submitting.

---

## Output Structure

```
results-insurance-all/{label}/pca{N}/reps{R}/{data_type}/seed_0/
results-insurance-all/{label}/pca{N}/reps{R}/{data_type}/seed_1/
...
results-insurance-all/{label}/pca{N}/reps{R}/{data_type}/global/   ← mean/std across seeds
```

Logs:
```
slurm/3-vqc-model-insurance/logs/{label}/pca{N}-reps{R}/
```

---


## 20-Seed Validation

Uses the 20-seed dataset at `/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/`.
`--files` takes data type filter strings (not filenames). `--num-seeds` controls how many seeds to run (default 10, max 20).

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3" \
  --num-seeds 20

# RAD-DINO
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings \
  --label rad-dino-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3" \
  --num-seeds 20

# ViT-Base Patch32-224 CLS
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3" \
  --num-seeds 20

# ViT-Base Patch32-224 GAP
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3" \
  --num-seeds 20

# ViT-Base Patch16-224 CLS
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "8,16,32,64" \
  --reps "1,2,3" \
  --num-seeds 20
```

---

## Monitor

```bash
squeue -u sebasmos
```

---

## Reproducibility

Paper subset: pca16, reps2. 5 embeddings × 1 config × 3 data types × 10 seeds = **150 runs**.
Partition: `mit_normal` (CPU only, expect ~30h per run). Run from `/orcd/pool/005/sebasmos/code/QML-MedImage`.

### 1. MedSigLIP-448

```bash
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds \
  --label medsiglip-448 \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "16" \
  --reps "2" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 2. RAD-DINO

```bash
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds \
  --label rad-dino \
  --files "data_type5,data_type9,data_type11" \
  --pca-features "16" \
  --reps "2" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 3. ViT-Base Patch32-224 (CLS token)

```bash
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --pca-features "16" \
  --reps "2" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 4. ViT-Base Patch32-224 (GAP token)

```bash
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-gap \
  --files "data_type5+gap_embedding,data_type9+gap_embedding,data_type11+gap_embedding" \
  --pca-features "16" \
  --reps "2" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```

### 5. ViT-Base Patch16-224 (CLS token)

```bash
bash slurm/3-vqc-model-insurance/launch_vqc_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings/20-seeds \
  --label vit-patch16-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --pca-features "16" \
  --reps "2" \
  --num-seeds 10 \
  --partition mit_normal \
  --results-base results-insurance-all
```
