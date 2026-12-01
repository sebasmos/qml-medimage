#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=svm_replicate_best
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Replication of best Classical SVM result: medsiglip-448, DT9, no_pca, C-grid.
# Seed_0 result: linear kernel, 0.773 acc / 0.754 AUC.
# Runs 10 seeds to validate stability for the paper.

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
conda activate qml-medimage

OUTPUT_DIR="tests/replication/svm_medsiglip_dt9_10seeds"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/replicate_${SLURM_JOB_ID}.log"

echo "=== Replication: Classical SVM best result ===" | tee "$LOG"
echo "  Model:        medsiglip-448"                  | tee -a "$LOG"
echo "  Data type:    data_type9 (no_pca only)"       | tee -a "$LOG"
echo "  Seeds:        10 (seed_0 through seed_9)"     | tee -a "$LOG"
echo "  C grid:       0.01,0.1,1,10,100"              | tee -a "$LOG"
echo "  Seed_0 ref:   linear, acc=0.773, auc=0.754"   | tee -a "$LOG"
date                                                   | tee -a "$LOG"

python -u scripts/svm_insurance-multi-seeds.py \
    --data_path   "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds" \
    --data_type_filter "data_type9" \
    --output_dir  "$OUTPUT_DIR" \
    --num_seeds   10 \
    --pca_components 0 \
    --c_values    0.01,0.1,1,10,100 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
