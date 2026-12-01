#!/bin/bash
# svm_pca_sweep.sh — Issue #29: Classical SVM at PCA-4/6/8 for fair comparison.
#
# Runs Classical SVM (all kernels) at PCA-4, PCA-6, PCA-8 for medsiglip-448 DT9.
# CPU-only jobs. Used to establish the fair classical baseline at the same
# feature dimensionality as QSVM at q4/q6/q8.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/svm_pca_sweep.sh [--dry-run]
#
# Results: tests/qubit_sweep/svm/<model>/data_type9/pca_{4,6,8}/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qubit_sweep/svm"
WORKER="tests/svm_pca_sweep_worker.sh"
DATA_TYPE="data_type9"
MODEL="medsiglip-448"
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"

echo "=== Classical SVM PCA sweep — Issue #29 ==="
echo "  Model:    $MODEL"
echo "  PCA dims: 4 6 8"
echo "  Data type: $DATA_TYPE"
echo "  Output:    $OUTPUT_BASE/"
echo ""

for PCA in 4 6 8; do
    # Check for any seed_0 output (any kernel)
    OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/pca_${PCA}/seed_0"
    if [[ -d "$OUT_CHECK" ]] && ls "$OUT_CHECK"/*/metrics_summary.csv &>/dev/null; then
        echo "[SKIP] pca=${PCA} — results already exist in $OUT_CHECK/"
        continue
    fi

    JOB_NAME="svm_pca${PCA}"
    CMD="sbatch \
        --export=ALL,PCA=${PCA},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] pca=${PCA}: $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] pca=${PCA} → job $JID"
    fi
done

echo ""
echo "Results:"
for PCA in 4 6 8; do
    echo "  pca=${PCA}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/pca_${PCA}/seed_0/"
done
