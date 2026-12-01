#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=08:00:00
#SBATCH --job-name=reps16_worker
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Data re-uploading (reps) comparison worker — q16 (Issue #12).
# Runs medsiglip-448 Hybrid QSVM trace q16 with varying reps.
# Required env vars: REPS, OUTPUT_BASE
# Optional env vars: DATA_TYPE (default: data_type9), MODEL_LABEL (default: medsiglip-448)

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

REPS="${REPS:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/reps_comparison_q16}"
DATA_TYPE="${DATA_TYPE:-data_type9}"
MODEL_LABEL="${MODEL_LABEL:-medsiglip-448}"

DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
DATA_FILE_FILTER="${DATA_TYPE}"

if [[ "$DATA_TYPE" == "data_type5" ]]; then
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/reps${REPS}"
else
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/reps${REPS}"
fi

LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}/${DATA_TYPE}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/reps${REPS}_${SLURM_JOB_ID}.log"

echo "=== Data re-uploading reps comparison q16 ===" | tee "$LOG"
echo "  Model:     $MODEL_LABEL"                       | tee -a "$LOG"
echo "  Data type: $DATA_TYPE"                         | tee -a "$LOG"
echo "  Qubits:    16"                                  | tee -a "$LOG"
echo "  Reps:      $REPS"                              | tee -a "$LOG"
echo "  Output:    $OUTPUT_DIR"                        | tee -a "$LOG"
date                                                    | tee -a "$LOG"

srun python -u scripts/qsvm_hybrid_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILE_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           16 \
    --normalize_method trace \
    --num_seeds        1 \
    --reps             "$REPS" \
    --c_values         0.01,0.1,1,10,100 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
