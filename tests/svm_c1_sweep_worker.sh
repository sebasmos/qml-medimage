#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=svm_c1
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Classical SVM C=1 sweep worker — forced C=1, variable PCA dim, CPU-only.
# Purpose: Reviewer robustness — explicit C=1 run proves C-invariant collapse claim.
# Issue: P32 (#32) — rad-dino + vit at PCA-4/6/8.
# Required env vars: PCA, MODEL_LABEL, DATA_DIR
# Optional env vars: OUTPUT_BASE (default: tests/c1_forced/svm), DATA_TYPE (default: data_type9)

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
conda activate qml-medimage

PCA="${PCA:?}"
MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/c1_forced/svm}"
DATA_TYPE="${DATA_TYPE:-data_type9}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/pca_${PCA}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}/${DATA_TYPE}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/pca${PCA}_${SLURM_JOB_ID}.log"

echo "=== Classical SVM C=1 forced (pca=${PCA}) ===" | tee "$LOG"
echo "  Model:       $MODEL_LABEL"                    | tee -a "$LOG"
echo "  Data type:   $DATA_TYPE"                      | tee -a "$LOG"
echo "  PCA dims:    $PCA"                            | tee -a "$LOG"
echo "  C:           1 (forced, no val-tuning)"       | tee -a "$LOG"
echo "  Data dir:    $DATA_DIR"                       | tee -a "$LOG"
echo "  Output:      $OUTPUT_DIR"                     | tee -a "$LOG"
date                                                   | tee -a "$LOG"
echo ""                                                | tee -a "$LOG"

python -u scripts/svm_insurance-multi-seeds.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --pca_components   "$PCA" \
    --c_values         1 \
    --num_seeds        1 \
    2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    for d in "$OUTPUT_DIR"/seed_0/*/metrics_summary.csv; do
        [[ -f "$d" ]] && echo "--- $d ---" | tee -a "$LOG" && cat "$d" | tee -a "$LOG"
    done
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
