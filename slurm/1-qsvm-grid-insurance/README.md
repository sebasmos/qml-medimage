# Pure Quantum SVM Grid Launcher (Insurance)

Submits pure quantum SVM (baseline) experiments over a **qubits** grid for any embedding folder.
Uses cuQuantum/cuTensorNet on GPU. Supports MPI multi-GPU parallelism (max 3 GPUs per partition).

## Table of Contents

1. [Options](#options)
2. [Output Structure](#output-structure)
3. [20-Seed Validation](#20-seed-validation)
4. [MPI Multi-GPU](#mpi-multi-gpu)
5. [Monitor](#monitor)
6. [Reproducibility](#reproducibility)

---

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *required* | Root directory containing `seed_N/` subdirectories (or a flat directory) |
| `--label` | *required* | Identifies the run, used as output subdir (e.g. `medclip-pca-500`, `rad-dino-20seeds`) |
| `--files` | *required* | Comma-separated data type filters (e.g. `data_type5,data_type9,data_type11`) |
| `--qubits` | `2,4,8,16` | Comma-separated qubit counts |
| `--num-seeds` | `10` | Number of seeds to process per data type |
| `--mpi-ranks` | `1` | MPI ranks (= GPUs) per job. Max 3 per partition. Pass matching `--gres`. |
| `--results-base` | `results-insurance-all` | Output root directory |
| `--mem` | `200G` | Memory per job |
| `--skip` | | Combos to skip, e.g. `"q2,q4"` |
| `--partition` | | SLURM partition override |
| `--gres` | | GPU resource (e.g. `gpu:l40s:2` when using `--mpi-ranks 2`) |
| `--dry-run` | | Preview without submitting |

Add `--dry-run` to preview without submitting.

---

## Output Structure

```
results-insurance-all/{label}/q{N}/{data_type}/seed_0/
results-insurance-all/{label}/q{N}/{data_type}/seed_1/
...
results-insurance-all/{label}/q{N}/{data_type}/global/   ← mean/std across seeds
```

Logs:
```
slurm/1-qsvm-grid-insurance/logs/{label}/q{N}/
```

---


## 20-Seed Validation

Uses the 20-seed dataset at `/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/`.
`--files` takes data type filter strings (not filenames). `--num-seeds` controls how many seeds to run (default 10, max 20).

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20

# RAD-DINO
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings \
  --label rad-dino-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20

# ViT-Base Patch32-224 CLS
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20

# ViT-Base Patch32-224 GAP
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20

# ViT-Base Patch16-224 CLS
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20
```

---

## MPI Multi-GPU

The quantum kernel computation is O(N²) pairs; distributing across P GPUs gives ~P× speedup.
MPI is already implemented in `qsvm_cuda_embeddings_insurance.py` via `data_partition()` in `qve/core.py`.
**Max 3 GPUs per partition.** `--mpi-ranks` and `--gres` GPU count must match.

```bash
# 2 GPUs per job (~2× speedup on kernel computation)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings \
  --label rad-dino-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20 \
  --mpi-ranks 2 \
  --gres "gpu:l40s:2"

# 3 GPUs per job (~3× speedup, maximum allowed)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings \
  --label rad-dino-20seeds \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4,8,16" \
  --num-seeds 20 \
  --mpi-ranks 3 \
  --gres "gpu:l40s:3"
```

To verify correctness before mass submission:
```bash
sbatch --export=ALL,DATA_DIR=/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings,DATA_TYPE_FILTER=data_type5,QUBITS=2 \
  slurm/test_mpi/mpi_correctness_test.sh
```

---

## Monitor

```bash
squeue -u sebasmos
```

---

## Reproducibility

5 embeddings × 4 qubits (2, 4, 8, 16) × 3 data types × 10 seeds = **600 runs**.
q2/q4: `mit_normal_gpu` (L40S GPU). q8/q16: `mit_preemptable` (H100 GPU). Run from `/orcd/pool/005/sebasmos/code/QML-MedImage`.

### 1. MedSigLIP-448

```bash
# q2, q4: mit_normal_gpu (L40S)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds \
  --label medsiglip-448 \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4" \
  --num-seeds 10 \
  --partition mit_normal_gpu \
  --gres "gpu:l40s:1" \
  --results-base results-insurance-all

# q8, q16: mit_preemptable (H100)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds \
  --label medsiglip-448 \
  --files "data_type5,data_type9,data_type11" \
  --qubits "8,16" \
  --num-seeds 10 \
  --partition mit_preemptable \
  --gres "gpu:h100:1" \
  --results-base results-insurance-all
```

### 2. RAD-DINO

```bash
# q2, q4: mit_normal_gpu (L40S)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds \
  --label rad-dino \
  --files "data_type5,data_type9,data_type11" \
  --qubits "2,4" \
  --num-seeds 10 \
  --partition mit_normal_gpu \
  --gres "gpu:l40s:1" \
  --results-base results-insurance-all

# q8, q16: mit_preemptable (H100)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds \
  --label rad-dino \
  --files "data_type5,data_type9,data_type11" \
  --qubits "8,16" \
  --num-seeds 10 \
  --partition mit_preemptable \
  --gres "gpu:h100:1" \
  --results-base results-insurance-all
```

### 3. ViT-Base Patch32-224 (CLS token)

Both CLS and GAP embeddings live in the same directory. The `+`-separated filter matches both data type and embedding type.

```bash
# q2, q4: mit_normal_gpu (L40S)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --qubits "2,4" \
  --num-seeds 10 \
  --partition mit_normal_gpu \
  --gres "gpu:l40s:1" \
  --results-base results-insurance-all

# q8, q16: mit_preemptable (H100)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --qubits "8,16" \
  --num-seeds 10 \
  --partition mit_preemptable \
  --gres "gpu:h100:1" \
  --results-base results-insurance-all
```

### 4. ViT-Base Patch32-224 (GAP token)

```bash
# q2, q4: mit_normal_gpu (L40S)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-gap \
  --files "data_type5+gap_embedding,data_type9+gap_embedding,data_type11+gap_embedding" \
  --qubits "2,4" \
  --num-seeds 10 \
  --partition mit_normal_gpu \
  --gres "gpu:l40s:1" \
  --results-base results-insurance-all

# q8, q16: mit_preemptable (H100)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds \
  --label vit-patch32-gap \
  --files "data_type5+gap_embedding,data_type9+gap_embedding,data_type11+gap_embedding" \
  --qubits "8,16" \
  --num-seeds 10 \
  --partition mit_preemptable \
  --gres "gpu:h100:1" \
  --results-base results-insurance-all
```

### 5. ViT-Base Patch16-224 (CLS token)

```bash
# q2, q4: mit_normal_gpu (L40S)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings/20-seeds \
  --label vit-patch16-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --qubits "2,4" \
  --num-seeds 10 \
  --partition mit_normal_gpu \
  --gres "gpu:l40s:1" \
  --results-base results-insurance-all

# q8, q16: mit_preemptable (H100)
bash slurm/1-qsvm-grid-insurance/launch_qsvm_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings/20-seeds \
  --label vit-patch16-cls \
  --files "data_type5+cls_embedding,data_type9+cls_embedding,data_type11+cls_embedding" \
  --qubits "8,16" \
  --num-seeds 10 \
  --partition mit_preemptable \
  --gres "gpu:h100:1" \
  --results-base results-insurance-all
```
