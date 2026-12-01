#!/bin/bash
# qsvm_multiseed.sh — Issue #26 (Multi-seed Pure QSVM q8 trace, rad-dino)
#
# rad-dino is the only embedding with all 20 seeds having insurance labels.
# Runs Pure QSVM trace q8 for 10 seeds to get mean±std statistics for the paper.
# Baseline (seed_0): acc=0.734 / AUC=0.631 / F1=0.496
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/qsvm_multiseed.sh [--dry-run]
#
# Results: tests/qsvm_multiseed/rad-dino/data_type9/global/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qsvm_multiseed"
WORKER="tests/qsvm_multiseed_worker.sh"
MODEL_LABEL="rad-dino"
DATA_TYPE="data_type9"
NUM_SEEDS=10
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"

SKIP_FILE="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/global/metrics_summary.csv"

echo "=== Multi-seed Pure QSVM q8 trace — rad-dino (Issue #26) ==="
echo "  Model:     $MODEL_LABEL"
echo "  Data type: $DATA_TYPE"
echo "  Num seeds: $NUM_SEEDS"
echo "  Data dir:  $DATA_DIR"
echo "  Output:    ${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/"
echo ""

TOTAL=0

if [[ -f "$SKIP_FILE" ]]; then
    echo "[SKIP] $MODEL_LABEL $DATA_TYPE — results already exist at $SKIP_FILE"
else
    JOB_NAME="qsvm_ms_raddino"
    CMD="sbatch \
        --export=ALL,MODEL_LABEL=${MODEL_LABEL},DATA_DIR=${DATA_DIR},DATA_TYPE=${DATA_TYPE},NUM_SEEDS=${NUM_SEEDS},OUTPUT_BASE=${OUTPUT_BASE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] $MODEL_LABEL $DATA_TYPE 10-seeds → job $JID"
    fi
    ((TOTAL++)) || true
fi

echo ""
echo "Total jobs submitted: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
echo "Key output: ${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/global/metrics_summary.csv"
echo "Baseline:   seed_0 acc=0.734 / AUC=0.631 / F1=0.496"
