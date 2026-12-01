#!/bin/bash
# multi_seed_all_models.sh — Issue #14 (Multi-seed Classical SVM, all models)
#
# Submits one sbatch job per model (medsiglip-448, rad-dino, vit-patch32-cls)
# using the multi_seed_svm_worker.sh worker. All jobs run in parallel.
# Targets DT9 (best split), 10 seeds, no PCA, C-grid 0.01-100.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/multi_seed_all_models.sh [--dry-run]
#
# Results: tests/multi_seed_svm/<model>/data_type9/global/no_pca/metrics_over_seeds.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/multi_seed_svm"
WORKER="tests/multi_seed_svm_worker.sh"
DATA_TYPE="data_type9"
NUM_SEEDS=10

# Model label → 20-seeds data directory
declare -A MODEL_DATA_DIRS
MODEL_DATA_DIRS["medsiglip-448"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
MODEL_DATA_DIRS["rad-dino"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
MODEL_DATA_DIRS["vit-patch32-cls"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"

echo "=== Multi-seed Classical SVM — All Models (Issue #14) ==="
echo "  Data type: $DATA_TYPE"
echo "  Num seeds: $NUM_SEEDS"
echo "  Output:    $OUTPUT_BASE/"
echo ""

TOTAL=0

for MODEL_LABEL in "medsiglip-448" "rad-dino" "vit-patch32-cls"; do
    DATA_DIR="${MODEL_DATA_DIRS[$MODEL_LABEL]}"
    OUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"
    SKIP_FILE="${OUT_DIR}/global/no_pca/metrics_over_seeds.csv"

    if [[ -f "$SKIP_FILE" ]]; then
        echo "[SKIP] $MODEL_LABEL $DATA_TYPE — results already exist at $SKIP_FILE"
        continue
    fi

    JOB_NAME="msvm_${MODEL_LABEL:0:8}_${DATA_TYPE}"
    CMD="sbatch \
        --export=ALL,DATA_DIR=${DATA_DIR},DATA_TYPE=${DATA_TYPE},NUM_SEEDS=${NUM_SEEDS},OUTPUT_BASE=${OUTPUT_BASE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] [$MODEL_LABEL] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] $MODEL_LABEL $DATA_TYPE → job $JID"
    fi
    ((TOTAL++)) || true
done

echo ""
echo "Total jobs submitted: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
for MODEL_LABEL in "medsiglip-448" "rad-dino" "vit-patch32-cls"; do
    echo "  ${MODEL_LABEL}: ${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/global/no_pca/metrics_over_seeds.csv"
done
