#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --job-name=qsvm_multiseed
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Multi-seed Pure QSVM q8 trace worker — Issue #26.
# Runs qsvm_cuda_embeddings_insurance.py with multiple seeds for one model.
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_TYPE, NUM_SEEDS, OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_TYPE="${DATA_TYPE:?}"
NUM_SEEDS="${NUM_SEEDS:?}"
OUTPUT_BASE="${OUTPUT_BASE:?}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${DATA_TYPE}_${SLURM_JOB_ID}.log"

echo "=== Multi-seed Pure QSVM q8 trace (Issue #26) ===" | tee "$LOG"
echo "  Model:            $MODEL_LABEL"                   | tee -a "$LOG"
echo "  Data type:        $DATA_TYPE"                     | tee -a "$LOG"
echo "  Qubits:           8"                              | tee -a "$LOG"
echo "  Normalize method: trace"                          | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100"             | tee -a "$LOG"
echo "  Num seeds:        $NUM_SEEDS"                     | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"                      | tee -a "$LOG"
echo "  Output:           $OUTPUT_DIR"                    | tee -a "$LOG"
date                                                       | tee -a "$LOG"
echo ""                                                    | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --normalize_method trace \
    --c_values         0.01,0.1,1,10,100 \
    --num_seeds        "$NUM_SEEDS" \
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
