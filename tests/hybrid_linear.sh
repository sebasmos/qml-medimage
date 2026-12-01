#!/bin/bash
# hybrid_linear.sh — Issue #25
#
# Hybrid QSVM with linear classical kernel: 3 models × DT9.
# One GPU job per model: K_quantum + K_classical(linear) computed ONCE,
# then sweeps α ∈ {0.1, 0.3, 0.5, 0.7, 0.9, 1.0} classically.
# Best α selected by val accuracy; all rows written to metrics_summary.csv.
#
# Motivation: best classical SVM uses linear kernel (0.773 acc).
# Current Hybrid rbf baseline: 0.744 acc.  Goal: beat both.
#
# Priority model: medsiglip-448 ⭐
# Models: medsiglip-448, rad-dino, vit-patch32-cls
# Data type: data_type9
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/hybrid_linear.sh [--dry-run]
#
# Results: tests/hybrid_linear/{model}/data_type9/seed_0/metrics_summary.csv
# Logs:    tests/hybrid_linear/logs/{model}/data_type9_{job_id}.log

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/hybrid_linear"
WORKER="tests/hybrid_linear_worker.sh"
DATA_TYPE="data_type9"

declare -A DATA_DIRS=(
    [medsiglip-448]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)

TOTAL=0
# medsiglip-448 first (priority ⭐)
for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
    OUT_DIR="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}"

    if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
        echo "[SKIP] ${MODEL}/${DATA_TYPE} — results already exist"
        continue
    fi

    JOB_NAME="hlin_${MODEL:0:12}_${DATA_TYPE: -1}"
    CMD="sbatch \
        --export=ALL,MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIRS[$MODEL]},DATA_TYPE=${DATA_TYPE},OUTPUT_BASE=${OUTPUT_BASE} \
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

echo ""
echo "Total jobs: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
echo "Compare:    review {model}/${DATA_TYPE}/seed_0/metrics_summary.csv for all α rows"
