#!/bin/bash
# multi_seed_svm.sh — Issue #14 (Multi-seed Classical SVM)
#
# Runs Classical SVM (linear, medsiglip-448, DT9, 10 seeds) to produce
# mean ± std statistics for the best confirmed config.
# Best config: medsiglip-448, linear kernel, DT9 (n=2371, 80/10/10), acc=0.773 seed_0.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/multi_seed_svm.sh [--dry-run]
#
# Results: tests/multi_seed_svm/medsiglip-448/data_type9/global/no_pca/metrics_over_seeds.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/multi_seed_svm"
WORKER="tests/multi_seed_svm_worker.sh"
MODEL_LABEL="medsiglip-448"
DATA_TYPE="data_type9"
NUM_SEEDS=10
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"

OUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"
SKIP_FILE="${OUT_DIR}/global/no_pca/metrics_over_seeds.csv"

echo "=== Multi-seed Classical SVM (Issue #14) ==="
echo "  Model:     $MODEL_LABEL"
echo "  Data type: $DATA_TYPE"
echo "  Num seeds: $NUM_SEEDS"
echo "  Data dir:  $DATA_DIR"
echo "  Output:    $OUT_DIR"
echo ""

TOTAL=0

if [[ -f "$SKIP_FILE" ]]; then
    echo "[SKIP] $MODEL_LABEL $DATA_TYPE — results already exist at $SKIP_FILE"
else
    JOB_NAME="msvm_${MODEL_LABEL:0:8}_${DATA_TYPE}"
    CMD="sbatch \
        --export=ALL,DATA_DIR=${DATA_DIR},DATA_TYPE=${DATA_TYPE},NUM_SEEDS=${NUM_SEEDS},OUTPUT_BASE=${OUTPUT_BASE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] $MODEL_LABEL $DATA_TYPE → job $JID"
    fi
    ((TOTAL++)) || true
fi

echo ""
echo "Total jobs submitted: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
echo "Key output: ${OUT_DIR}/global/no_pca/metrics_over_seeds.csv"
