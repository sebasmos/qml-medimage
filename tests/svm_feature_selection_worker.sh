#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=svm_featsel
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Classical SVM Feature Selection worker — MI or kPCA at k=4/6, C=1 forced.
# Experiment #34: Tests robustness of quantum advantage to PCA choice.
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_TYPE, K, METHOD, OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_TYPE="${DATA_TYPE:?}"
K="${K:?}"
METHOD="${METHOD:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/feature_selection/svm}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/${METHOD}_k${K}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${METHOD}_k${K}_${SLURM_JOB_ID}.log"

echo "=== Classical SVM Feature Selection (#34) ===" | tee "$LOG"
echo "  Model:    $MODEL_LABEL"                       | tee -a "$LOG"
echo "  Method:   $METHOD  k=$K"                      | tee -a "$LOG"
echo "  DataType: $DATA_TYPE"                          | tee -a "$LOG"
echo "  C:        1 (forced, no val-tuning)"           | tee -a "$LOG"
echo "  DataDir:  $DATA_DIR"                           | tee -a "$LOG"
echo "  Output:   $OUTPUT_DIR"                         | tee -a "$LOG"
date                                                    | tee -a "$LOG"
echo ""                                                 | tee -a "$LOG"

python -u scripts/svm_feature_selection.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --k                "$K" \
    --feature_method   "$METHOD" \
    --c_values         1 \
    --num_seeds        1 \
    2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    METRICS="${OUTPUT_DIR}/seed_0/metrics_summary.csv"
    if [[ -f "$METRICS" ]]; then
        echo "--- $METRICS ---" | tee -a "$LOG"
        cat "$METRICS" | tee -a "$LOG"
    fi
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
