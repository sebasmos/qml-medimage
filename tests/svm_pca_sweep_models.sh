#!/bin/bash
# svm_pca_sweep_models.sh — Issue #29 extension: Classical SVM PCA for rad-dino + vit-patch32-cls.
#
# Runs Classical SVM at PCA-4, PCA-6, PCA-8 for rad-dino and vit-patch32-cls DT9.
# CPU-only jobs. Establishes fair classical baselines at the same feature count as QSVM.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/svm_pca_sweep_models.sh [--dry-run]
#
# Results: tests/qubit_sweep/svm/<model>/<data_type>/pca_{4,6,8}/seed_0/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qubit_sweep/svm"
WORKER="tests/svm_pca_sweep_worker.sh"

declare -A DATA_DIRS=(
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A DATA_TYPES=(
    [rad-dino]="data_type9"
    [vit-patch32-cls]="data_type9+cls_embedding"
)

echo "=== Classical SVM PCA sweep (multi-model) — Issue #29 extension ==="
echo "  Models:   rad-dino  vit-patch32-cls"
echo "  PCA dims: 4  6  8"
echo "  Output:   $OUTPUT_BASE/"
echo ""

for MODEL in rad-dino vit-patch32-cls; do
    DATA_DIR="${DATA_DIRS[$MODEL]}"
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for PCA in 4 6 8; do
        OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/pca_${PCA}/seed_0"
        if [[ -d "$OUT_CHECK" ]] && ls "$OUT_CHECK"/*/metrics_summary.csv &>/dev/null; then
            echo "[SKIP] ${MODEL} pca=${PCA} — results already exist"
            continue
        fi

        JOB_NAME="${MODEL:0:6}_p${PCA}"
        CMD="sbatch \
            --export=ALL,PCA=${PCA},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
            --job-name=${JOB_NAME} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] ${MODEL} pca=${PCA}: $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] ${MODEL} pca=${PCA} → job $JID"
        fi
    done
done

echo ""
echo "Results:"
for MODEL in rad-dino vit-patch32-cls; do
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for PCA in 4 6 8; do
        echo "  ${MODEL} pca=${PCA}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/pca_${PCA}/seed_0/"
    done
done
