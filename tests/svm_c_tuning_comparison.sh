#!/bin/bash
# svm_c_tuning_comparison.sh — Issue #10 (Classical SVM branch)
#
# Evaluates C-parameter tuning for Classical SVM using a grid search
# over C in {0.01, 0.1, 1, 10, 100} on seed_0, pca=16.
# 3 models × 2 data_types = 6 CPU jobs on mit_normal.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/svm_c_tuning_comparison.sh [--dry-run]

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/c_tuning_comparison/svm"
WORKER="tests/svm_c_tuning_comparison_worker.sh"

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
for DATA_TYPE in data_type5 data_type9; do
    for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
        if [[ "$DATA_TYPE" == "data_type5" ]]; then
            FILTER="${FILTERS_DT5[$MODEL]}"
        else
            FILTER="${FILTERS_DT9[$MODEL]}"
        fi

        OUT_DIR="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}"

        if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
            echo "[SKIP] ${MODEL}/${DATA_TYPE} — results already exist"
            continue
        fi

        JOB_NAME="svmct_${MODEL:0:8}_${DATA_TYPE: -1}"

        if $DRY_RUN; then
            echo "[DRY ] ${MODEL}/${DATA_TYPE} → ${JOB_NAME} (out: ${OUT_DIR})"
        else
            JID=$(sbatch \
                --job-name="${JOB_NAME}" \
                --export=ALL,MODEL_LABEL="${MODEL}",DATA_DIR="${DATA_DIRS[$MODEL]}",DATA_FILE_FILTER="${FILTER}",OUTPUT_DIR="${OUT_DIR}",DATA_TYPE="${DATA_TYPE}" \
                "$WORKER" | awk '{print $NF}')
            echo "[SUB ] ${MODEL}/${DATA_TYPE} → job ${JID} (${JOB_NAME})"
        fi
        ((TOTAL++)) || true
    done
done

echo ""
echo "Total submitted: $TOTAL"
echo "Results: ${OUTPUT_BASE}/{model}/{data_type}/seed_0/metrics_summary.csv"
