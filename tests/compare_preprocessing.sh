#!/bin/bash
# compare_preprocessing.sh
#
# Benchmarks 4 preprocessing variants × 3 top models × 1 seed = 12 jobs.
# Uses hybrid QSVM (trace, q8) on data_type5 seed_0 — the config that gave
# the best single-seed insurance results.
#
# Variants:
#   legacy      — original behavior (combined scaler, [-1, 1])
#   fix_leakage — train-only scaler, [-1, 1]
#   pi_angles   — combined scaler, [-pi, pi]
#   both        — train-only scaler, [-pi, pi]
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/compare_preprocessing.sh [--dry-run]
#
# Results land in: tests/preproc_comparison/{model}/{variant}/
# Compare with:    tests/compare_preprocessing_summary.py

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/preproc_comparison"
WORKER="tests/compare_preprocessing_worker.sh"

VARIANTS="legacy fix_leakage pi_angles both"

# Top 3 models: label, data_dir, data_type_filter (data_type5 only for speed)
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

        # Skip if already completed
        if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
            echo "[SKIP] ${MODEL}/${VARIANT} — results already exist"
            continue
        fi

        CMD="sbatch \
            --export=ALL,MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIRS[$MODEL]},DATA_FILE_FILTER=${FILTERS[$MODEL]},VARIANT=${VARIANT},OUTPUT_BASE=${OUTPUT_BASE} \
            --job-name=preproc_${MODEL}_${VARIANT} \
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
echo "Compare:    python tests/compare_preprocessing_summary.py"
