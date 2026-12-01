#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=multi_seed_svm
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Multi-seed Classical SVM worker — Issue #14.
# Runs svm_insurance-multi-seeds.py for one model/data_type combination.
# Required env vars: DATA_DIR, DATA_TYPE, NUM_SEEDS, OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
conda activate qml-medimage

DATA_DIR="${DATA_DIR:?}"
DATA_TYPE="${DATA_TYPE:?}"
NUM_SEEDS="${NUM_SEEDS:?}"
OUTPUT_BASE="${OUTPUT_BASE:?}"

OUTPUT_DIR="${OUTPUT_BASE}/medsiglip-448/${DATA_TYPE}"
LOG_DIR="${OUTPUT_BASE}/logs/medsiglip-448"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${DATA_TYPE}_${SLURM_JOB_ID}.log"

echo "=== Multi-seed Classical SVM ===" | tee "$LOG"
echo "  Data dir:  $DATA_DIR"           | tee -a "$LOG"
echo "  Data type: $DATA_TYPE"          | tee -a "$LOG"
echo "  Num seeds: $NUM_SEEDS"          | tee -a "$LOG"
echo "  Output:    $OUTPUT_DIR"         | tee -a "$LOG"
echo "  C grid:    0.01,0.1,1,10,100"  | tee -a "$LOG"
echo "  PCA:       none (full emb)"     | tee -a "$LOG"
date                                    | tee -a "$LOG"

srun python -u scripts/svm_insurance-multi-seeds.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --num_seeds        "$NUM_SEEDS" \
    --output_dir       "$OUTPUT_DIR" \
    --c_values         0.01,0.1,1,10,100 \
    --pca_components   0 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
