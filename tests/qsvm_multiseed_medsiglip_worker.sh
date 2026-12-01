#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --job-name=qsvm_ms_medsiglip
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Multi-seed Pure QSVM q8 trace — medsiglip-448, 10 seeds — Issue #28.
# medsiglip-448 seeds 1-19 were FIXED (patch_insurance_labels.py on 2026-04-02).
# Runs 10 seeds sequentially; each seed takes ~1-2h → 400G mem, 48h wall time.
#
# Baseline (seed_0): 0.756 acc / 0.686 AUC / F1=0.554
# Output: tests/qsvm_multiseed/medsiglip-448/data_type9/

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

OUTPUT_DIR="tests/qsvm_multiseed/medsiglip-448/data_type9"
LOG_DIR="tests/qsvm_multiseed/logs/medsiglip-448"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/data_type9_${SLURM_JOB_ID}.log"

echo "=== Multi-seed Pure QSVM q8 trace — medsiglip-448 (Issue #28) ===" | tee "$LOG"
echo "  Model:            medsiglip-448"                                   | tee -a "$LOG"
echo "  Data type:        data_type9"                                      | tee -a "$LOG"
echo "  Qubits:           8"                                               | tee -a "$LOG"
echo "  Normalize method: trace"                                           | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100"                              | tee -a "$LOG"
echo "  Num seeds:        10 (seeds 0-9)"                                  | tee -a "$LOG"
echo "  Memory:           400G (10 seeds × ~1-2h sequentially)"           | tee -a "$LOG"
echo "  Baseline (seed_0): 0.756 acc / 0.686 AUC / F1=0.554"             | tee -a "$LOG"
echo "  Output:           $OUTPUT_DIR"                                     | tee -a "$LOG"
date                                                                        | tee -a "$LOG"
echo ""                                                                     | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds \
    --data_type_filter data_type9 \
    --output_dir tests/qsvm_multiseed/medsiglip-448/data_type9 \
    --qubits 8 \
    --normalize_method trace \
    --c_values 0.01,0.1,1,10,100 \
    --num_seeds 10 \
    2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    if [[ -f "$OUTPUT_DIR/global/metrics_summary.csv" ]]; then
        echo "--- metrics_summary.csv ---" | tee -a "$LOG"
        cat "$OUTPUT_DIR/global/metrics_summary.csv" | tee -a "$LOG"
    fi
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
