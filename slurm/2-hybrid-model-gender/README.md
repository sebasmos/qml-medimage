# Hybrid QSVM Grid Launcher (Gender)

Submits QSVM hybrid experiments over a **metric x qubit** grid for any embedding folder.
Predicts **gender** (M/F) instead of insurance type. Uses parquet and pkl files.
One command = one full grid. All parameters are explicit.

## Usage

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir <PATH_TO_FOLDER_WITH_PARQUETS> \
  --label <NAME> \
  --files "<file1.parquet,file2.parquet,...>" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"
```

Add `--dry-run` to preview without submitting.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *required* | Folder containing parquet files |
| `--label` | *required* | Identifies the embedding (e.g. `medsiglip-448`) |
| `--files` | *required* | Comma-separated parquet filenames to process |
| `--qubits` | `2,4,8,16` | Comma-separated qubit counts |
| `--metrics` | `cosine,trace,frobenius` | Comma-separated normalization methods |
| `--mem` | `250G` | Memory per job |
| `--partition` | (from worker) | Override SBATCH partition |
| `--gres` | (from worker) | Override GPU type |
| `--skip` | | Combos to skip, e.g. `"cosine/q2,cosine/q4"` |
| `--dry-run` | | Preview without submitting |

## Output structure

```
results-gender-all/hybrid-results-gender/{label}/{metric}/q{N}/{data_type}/

results-gender-all/hybrid-results-gender/
├── medsiglip-448/cosine/q2/data_type5/
├── medsiglip-448/trace/q8/data_type9/
├── rad-dino/frobenius/q16/data_type11/
├── vit-patch16-cls/cosine/q4/data_type5/
└── vit-patch32-gap/trace/q8/data_type9/
```

## Logs

```
slurm/hybrid-model-gender/logs/{label}/{metric}-q{N}/
```

## Monitor

```bash
squeue -u sebasmos
```

## Reproduce: All embeddings (10 models x 3 metrics x 4 qubits x 3 data types = 360 runs)

```bash
cd /home/sebasmos/orcd/pool/code/QML-MedImage

# MedSigLIP-448 (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings \
  --label medsiglip-448 \
  --files "data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet,data_type11_n2371_seed0_medsiglip_448.parquet" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# RAD-DINO (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds/seed_0 \
  --label rad-dino \
  --files "data_type5_n1998_seed0_rad_dino.parquet,data_type9_n2370_seed0_rad_dino.parquet,data_type11_n2370_seed0_rad_dino.parquet" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# ViT-Base Patch16-224 CLS (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-cls \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# ViT-Base Patch16-224 GAP (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings \
  --label vit-patch16-gap \
  --files "data_type5_n1999_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# ViT-Base Patch32-224 CLS (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-cls \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# ViT-Base Patch32-224 GAP (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings \
  --label vit-patch32-gap \
  --files "data_type5_n1999_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# MedCLIP PCA-100 (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-100 \
  --label medclip-pca-100 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# MedCLIP PCA-500 (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-500 \
  --label medclip-pca-500 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# MedCLIP PCA-1000 (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1000 \
  --label medclip-pca-1000 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"

# MedCLIP PCA-1999 (36 runs)
bash slurm/hybrid-model-gender/launch_hybrid_grid.sh \
  --data-dir /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999 \
  --label medclip-pca-1999 \
  --files "data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl" \
  --qubits "2,4,8,16" \
  --metrics "cosine,trace,frobenius"
```

## Experiment Status (last updated: 2026-03-23)

GPU: H100, 250G RAM, 8 CPUs, mit_preemptable partition.
Grid: 3 metrics (cosine, trace, frobenius) x 4 qubits (2, 4, 8, 16) x 3 data types (5, 9, 11) = 36 runs per model.
Total: 10 models x 36 = 360 runs.
Output: `results-gender-all/hybrid-results-gender/`

| Model | Status | On Disk | Notes |
|-------|:------:|:-------:|-------|
| medclip-pca-100 | [X] | 36/36 | complete |
| medclip-pca-500 | [R] | 18/36 | trace/q8,q16 RUNNING (11107940,11107941); frob/q2,q4,q8→mit_normal_gpu (11108042-44); frob/q16→preemptable (11108045) |
| medclip-pca-1000 | [R] | 0/36 | q2,q4,q8→mit_normal_gpu (11108046-55); q16→preemptable (11108069-71) |
| medclip-pca-1999 | [R] | 0/36 | q2,q4,q8→mit_normal_gpu (11108072-80); q16→preemptable (11108081-84) |
| medsiglip-448 | [X] | 36/36 | complete |
| rad-dino | [X] | 36/36 | complete |
| vit-patch16-cls | [X] | 36/36 | complete |
| vit-patch16-gap | [X] | 36/36 | complete |
| vit-patch32-cls | [X] | 36/36 | complete |
| vit-patch32-gap | [X] | 36/36 | complete |

### Status key

- `[X]` = done, results verified on disk
- `[R]` = running
- `[ ]` = not started
- `[!]` = failed / needs rerun
