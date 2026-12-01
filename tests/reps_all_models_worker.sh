#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --job-name=reps_worker
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Data re-uploading (reps) comparison worker — all models (extends Issue #12).
# Runs Pure QSVM trace q8 with varying reps for any model.
# Required env vars: REPS, MODEL_LABEL, DATA_DIR, OUTPUT_BASE
# Optional env vars: DATA_TYPE (default: data_type9)

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

REPS="${REPS:?}"
MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/reps_comparison}"
DATA_TYPE="${DATA_TYPE:-data_type9}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/reps${REPS}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}/${DATA_TYPE}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/reps${REPS}_${SLURM_JOB_ID}.log"

echo "=== Data re-uploading reps comparison q8 (all models) ===" | tee "$LOG"
echo "  Model:            $MODEL_LABEL"                            | tee -a "$LOG"
echo "  Data type:        $DATA_TYPE"                              | tee -a "$LOG"
echo "  Qubits:           8"                                       | tee -a "$LOG"
echo "  Reps:             $REPS"                                   | tee -a "$LOG"
echo "  Normalize method: trace"                                    | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100"                       | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"                               | tee -a "$LOG"
echo "  Output:           $OUTPUT_DIR"                             | tee -a "$LOG"
date                                                                | tee -a "$LOG"
echo ""                                                             | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --reps             "$REPS" \
    --normalize_method trace \
    --c_values         0.01,0.1,1,10,100 \
    --num_seeds        1 \
    2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    if [[ -f "$OUTPUT_DIR/seed_0/metrics_summary.csv" ]]; then
        echo "--- metrics_summary.csv ---" | tee -a "$LOG"
        cat "$OUTPUT_DIR/seed_0/metrics_summary.csv" | tee -a "$LOG"
    fi
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
