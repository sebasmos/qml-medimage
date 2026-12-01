#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=ct_cmp_q16
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# C-parameter tuning comparison worker — q16 variant (Issue #10).
# Runs one model with C-grid search at q16. Called by c_tuning_comparison_q16.sh.
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_FILE_FILTER, OUTPUT_BASE
# Optional env vars: DATA_TYPE (default: data_type5)

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_FILE_FILTER="${DATA_FILE_FILTER:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/c_tuning_comparison_q16}"
DATA_TYPE="${DATA_TYPE:-data_type5}"

# DT5 uses legacy path (no data_type subdir); DT9 adds data_type subdir
if [[ "$DATA_TYPE" == "data_type5" ]]; then
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}"
else
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"
fi
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}/${DATA_TYPE}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/c_tuning_${SLURM_JOB_ID}.log"

echo "=== C-parameter tuning comparison q16 ===" | tee "$LOG"
echo "  Model:     $MODEL_LABEL"                  | tee -a "$LOG"
echo "  Data type: $DATA_TYPE"                    | tee -a "$LOG"
echo "  Qubits:    16"                            | tee -a "$LOG"
echo "  Data:      $DATA_DIR (filter: $DATA_FILE_FILTER)" | tee -a "$LOG"
echo "  Output:    $OUTPUT_DIR"                   | tee -a "$LOG"
echo "  C grid:    0.01,0.1,1,10,100"             | tee -a "$LOG"
date                                               | tee -a "$LOG"

srun python -u scripts/qsvm_hybrid_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILE_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           16 \
    --normalize_method trace \
    --num_seeds        1 \
    --c_values         0.01,0.1,1,10,100 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
