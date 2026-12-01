#!/bin/bash
# svm_feature_selection.sh — Experiment #34: Feature Selection Alternatives
#
# Runs Classical SVM with MI (SelectKBest) and kPCA (KernelPCA rbf) at k=4/6
# for all 3 models (medsiglip-448, rad-dino, vit-patch32-cls), C=1 forced.
#
# If classical SVM still collapses under MI/kPCA at k=4/6, quantum advantage
# is robust to the choice of dimensionality reduction — PCA is not special.
#
# 12 jobs total: 2 methods × 2 k values × 3 models
# CPU-only, ~30min each, mit_normal partition.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/svm_feature_selection.sh [--dry-run]
#
# Results: tests/feature_selection/svm/<model>/<data_type>/{mi,kpca}_k{4,6}/seed_0/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/feature_selection/svm"
WORKER="tests/svm_feature_selection_worker.sh"

declare -A DATA_DIRS=(
    [medsiglip-448]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A DATA_TYPES=(
    [medsiglip-448]="data_type9"
    [rad-dino]="data_type9"
    [vit-patch32-cls]="data_type9+cls_embedding"
)

echo "=== Classical SVM Feature Selection — Experiment #34 ==="
echo "  Methods:   mi  kpca"
echo "  k values:  4  6"
echo "  Models:    medsiglip-448  rad-dino  vit-patch32-cls"
echo "  C:         1 (forced)"
echo "  Partition: mit_normal CPU 32G 1h"
echo "  Output:    $OUTPUT_BASE/"
echo ""

JOB_IDS=()

for METHOD in mi kpca; do
    for K in 4 6; do
        for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
            DATA_DIR="${DATA_DIRS[$MODEL]}"
            DATA_TYPE="${DATA_TYPES[$MODEL]}"

            OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/${METHOD}_k${K}/seed_0"
            if [[ -d "$OUT_CHECK" ]] && [[ -f "${OUT_CHECK}/metrics_summary.csv" ]]; then
                echo "[SKIP] ${MODEL} ${METHOD}_k${K} — results already exist"
                continue
            fi

            JOB_NAME="${MODEL:0:5}_${METHOD}k${K}"

            CMD="sbatch \
                --export=ALL,MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},DATA_TYPE=${DATA_TYPE},K=${K},METHOD=${METHOD},OUTPUT_BASE=${OUTPUT_BASE} \
                --job-name=${JOB_NAME} \
                $WORKER"

            if $DRY_RUN; then
                echo "[DRY-RUN] ${MODEL} ${METHOD} k=${K}: $CMD"
            else
                JID=$(eval "$CMD" | awk '{print $NF}')
                JOB_IDS+=("$JID")
                echo "[SUBMITTED] ${MODEL} ${METHOD} k=${K} → job $JID  (mit_normal CPU 32G 1h)"
            fi
        done
    done
done

echo ""
if [[ ${#JOB_IDS[@]} -gt 0 ]]; then
    echo "Submitted job IDs: ${JOB_IDS[*]}"
fi
echo ""
echo "Expected output paths:"
for METHOD in mi kpca; do
    for K in 4 6; do
        for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
            DATA_TYPE="${DATA_TYPES[$MODEL]}"
            echo "  ${MODEL} ${METHOD}_k${K}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/${METHOD}_k${K}/seed_0/"
        done
    done
done
