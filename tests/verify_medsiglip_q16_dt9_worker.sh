#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=verify_q16_medsiglip
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Verification experiment: medsiglip-448 q=16, trace normalization, DT9, seed_0.
#
# Context: The best claimed result (acc≈0.7563) comes from the classical SVM
# (no_pca, rbf kernel) in c_tuning_comparison/svm/medsiglip-448/data_type9/.
# The corresponding QSVM q16 result has never completed: all prior q16 DT9 runs
# OOM'd at ~100GB during "Computing operands..." (c_tuning_comparison_q16).
#
# This run requests 400G on h100 nodes (node2501/2900-2901 have ~2TB).
# Script: qsvm_cuda_embeddings_insurance.py (pure QSVM — simpler than hybrid).
# If this also OOMs, chunked kernel computation will be investigated.
#
# Output: tests/verify_q16_medsiglip/
# Log:    tests/verify_q16_medsiglip/logs/verify_${SLURM_JOB_ID}.log

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

OUTPUT_DIR="tests/verify_q16_medsiglip/seed_0"
LOG_DIR="tests/verify_q16_medsiglip/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/verify_${SLURM_JOB_ID}.log"

DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
DATA_FILTER="data_type9"

echo "=== Verify medsiglip-448 q=16 trace DT9 ===" | tee "$LOG"
echo "  Model:            medsiglip-448"           | tee -a "$LOG"
echo "  Qubits:           16"                      | tee -a "$LOG"
echo "  Normalize method: trace"                   | tee -a "$LOG"
echo "  Data type:        DT9 (n=2371)"            | tee -a "$LOG"
echo "  Seed:             0"                       | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100"       | tee -a "$LOG"
echo "  Memory:           400G"                    | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"               | tee -a "$LOG"
echo "  Output dir:       $OUTPUT_DIR"             | tee -a "$LOG"
date                                               | tee -a "$LOG"
echo ""                                            | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           16 \
    --normalize_method trace \
    --num_seeds        1 \
    --c_values         0.01,0.1,1,10,100 \
    2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
echo ""                                            | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    if [[ -f "$OUTPUT_DIR/metrics_summary.csv" ]]; then
        echo "--- metrics_summary.csv ---" | tee -a "$LOG"
        cat "$OUTPUT_DIR/metrics_summary.csv" | tee -a "$LOG"
    fi
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
