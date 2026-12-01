#!/bin/bash
# c_tuning_comparison.sh — Issue #10
#
# Evaluates C-parameter tuning for Hybrid QSVM using a grid search
# over C in {0.01, 0.1, 1, 10, 100} on the best single-seed config:
# Hybrid QSVM trace q8, data_type5 + data_type9, seed_0.
#
# Top 3 models × 2 data_types = 6 GPU jobs.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/c_tuning_comparison.sh [--dry-run]
#
# Results: tests/c_tuning_comparison/{model}/seed_0/          (DT5)
#          tests/c_tuning_comparison/{model}/data_type9/seed_0/ (DT9)
# Compare: review metrics_summary.csv and best_c values per seed

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/c_tuning_comparison"
WORKER="tests/c_tuning_comparison_worker.sh"
DATA_TYPES="data_type5 data_type9"

declare -A DATA_DIRS=(
    [medsiglip-448]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A FILTERS_DT5=(
    [medsiglip-448]="data_type5"
    [rad-dino]="data_type5"
    [vit-patch32-cls]="data_type5+cls_embedding"
)
declare -A FILTERS_DT9=(
    [medsiglip-448]="data_type9"
    [rad-dino]="data_type9"
    [vit-patch32-cls]="data_type9+cls_embedding"
)

TOTAL=0
for DATA_TYPE in $DATA_TYPES; do
    for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
        # Select filter based on data type
        if [[ "$DATA_TYPE" == "data_type5" ]]; then
            FILTER="${FILTERS_DT5[$MODEL]}"
        else
            FILTER="${FILTERS_DT9[$MODEL]}"
        fi

        # DT5 uses legacy path (no data_type subdir); DT9 adds data_type subdir
        if [[ "$DATA_TYPE" == "data_type5" ]]; then
            OUT_DIR="${OUTPUT_BASE}/${MODEL}"
        else
            OUT_DIR="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}"
        fi

        if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
            echo "[SKIP] ${MODEL}/${DATA_TYPE} — results already exist"
            continue
        fi

        # Truncate job name to fit SLURM 20-char limit
        JOB_NAME="ctune_${MODEL:0:10}_${DATA_TYPE: -1}"
        CMD="sbatch \
            --export=ALL,MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIRS[$MODEL]},DATA_FILE_FILTER=${FILTER},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
            --job-name=${JOB_NAME} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] ${MODEL}/${DATA_TYPE} → job $JID"
        fi
        ((TOTAL++)) || true
    done
done

echo ""
echo "Total jobs: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
echo "Compare:    review seed_*/metrics_summary.csv for best_c column"
