#!/bin/bash
# balanced_comparison.sh
#
# Compares class_weight='balanced' vs default (unbalanced) SVC
# on the best single-seed config: Hybrid QSVM trace q8, data_type5, seed_0.
#
# Top 3 models × 2 variants = 6 jobs.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/balanced_comparison.sh [--dry-run]
#
# Results: tests/balanced_comparison/{model}/{balanced|unbalanced}/seed_0/
# Compare: python tests/balanced_comparison_summary.py

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/balanced_comparison"
WORKER="tests/balanced_comparison_worker.sh"
VARIANTS="unbalanced balanced"

declare -A DATA_DIRS=(
    [medsiglip-448]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A FILTERS=(
    [medsiglip-448]="data_type5"
    [rad-dino]="data_type5"
    [vit-patch32-cls]="data_type5+cls_embedding"
)

TOTAL=0
for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
    for VARIANT in $VARIANTS; do
        OUT_DIR="${OUTPUT_BASE}/${MODEL}/${VARIANT}"

        if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
            echo "[SKIP] ${MODEL}/${VARIANT} — results already exist"
            continue
        fi

        CMD="sbatch \
            --export=ALL,MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIRS[$MODEL]},DATA_FILE_FILTER=${FILTERS[$MODEL]},VARIANT=${VARIANT},OUTPUT_BASE=${OUTPUT_BASE} \
            --job-name=bal_${MODEL}_${VARIANT} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] ${MODEL}/${VARIANT} → job $JID"
        fi
        ((TOTAL++)) || true
    done
done

echo ""
echo "Total jobs: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
echo "Compare:    python tests/balanced_comparison_summary.py"
