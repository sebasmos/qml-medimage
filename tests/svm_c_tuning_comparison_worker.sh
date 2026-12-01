#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=svm_ctune
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Classical SVM C-tuning comparison worker (Issue #10).
# CPU-only — runs svm_insurance-multi-seeds.py with C-grid search.
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_FILE_FILTER, OUTPUT_DIR, DATA_TYPE
# C grid: 0.01, 0.1, 1, 10, 100

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_FILE_FILTER="${DATA_FILE_FILTER:?}"
OUTPUT_DIR="${OUTPUT_DIR:?}"
DATA_TYPE="${DATA_TYPE:-data_type5}"

LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/svm_ctune_${SLURM_JOB_ID}.log"

echo "=== Classical SVM C-tuning comparison ===" | tee "$LOG"
echo "  Model:     $MODEL_LABEL"                 | tee -a "$LOG"
echo "  Data type: $DATA_TYPE"                   | tee -a "$LOG"
echo "  Filter:    $DATA_FILE_FILTER"            | tee -a "$LOG"
echo "  Output:    $OUTPUT_DIR"                  | tee -a "$LOG"
echo "  C grid:    0.01,0.1,1,10,100"            | tee -a "$LOG"
date                                              | tee -a "$LOG"

python -u scripts/svm_insurance-multi-seeds.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILE_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --num_seeds        1 \
    --pca_components   16 \
    --c_values         0.01,0.1,1,10,100 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
