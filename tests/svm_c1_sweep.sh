#!/bin/bash
# svm_c1_sweep.sh — P32 (#32): Classical SVM C=1 for rad-dino + vit at PCA-4/6/8.
#
# Purpose: Reviewer robustness — explicit C=1 run proves the "C-invariant collapse"
# claim bulletproof. rad-dino and vit classical SVM collapse regardless of C at PCA-4/6.
# CPU-only jobs, ~30min each.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/svm_c1_sweep.sh [--dry-run]
#
# Results: tests/c1_forced/svm/<model>/<data_type>/pca_{4,6,8}/seed_0/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/c1_forced/svm"
WORKER="tests/svm_c1_sweep_worker.sh"

declare -A DATA_DIRS=(
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A DATA_TYPES=(
    [rad-dino]="data_type9"
    [vit-patch32-cls]="data_type9+cls_embedding"
)

echo "=== Classical SVM C=1 sweep — P32 (#32) ==="
echo "  Models:    rad-dino  vit-patch32-cls"
echo "  PCA dims:  4  6  8"
echo "  C:         1 (forced)"
echo "  Partition: mit_normal CPU 32G 1h"
echo "  Output:    $OUTPUT_BASE/"
echo ""

for MODEL in rad-dino vit-patch32-cls; do
    DATA_DIR="${DATA_DIRS[$MODEL]}"
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for PCA in 4 6 8; do
        OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/pca_${PCA}/seed_0"
        if [[ -d "$OUT_CHECK" ]] && ls "$OUT_CHECK"/*/metrics_summary.csv &>/dev/null 2>&1; then
            echo "[SKIP] ${MODEL} pca=${PCA} — results already exist"
            continue
        fi

        JOB_NAME="${MODEL:0:5}_c1p${PCA}"
        CMD="sbatch \
            --export=ALL,PCA=${PCA},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
            --job-name=${JOB_NAME} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] ${MODEL} pca=${PCA}: $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] ${MODEL} pca=${PCA} C=1 → job $JID  (mit_normal CPU 32G 1h)"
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
