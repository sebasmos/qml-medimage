#!/bin/bash
# bandwidth_comparison_q16.sh — Issue #8 (q16 variant)
# 3 models × 5 γ values × 2 data_types = 30 jobs for Hybrid QSVM q16
# Hybrid QSVM trace q16, data_type5 + data_type9, seed_0

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/bandwidth_comparison_q16"
WORKER="tests/bandwidth_comparison_worker_q16.sh"
VARIANTS="0.25 0.5 1.0 1.5 2.0"
DATA_TYPES="data_type5 data_type9"

declare -A DATA_DIRS=(
    [medsiglip-448]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A FILTERS_DT5=(
    [medsiglip-448]="data_type5"
    [rad-dino]="data_type5"
    [vit-patch32-cls]="data_type5+cls_embedding"
)
declare -A FILTERS_DT9=(
    [medsiglip-448]="data_type9"
    [rad-dino]="data_type9"
    [vit-patch32-cls]="data_type9+cls_embedding"
)

TOTAL=0
for DATA_TYPE in $DATA_TYPES; do
    for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
        # Select filter based on data type
        if [[ "$DATA_TYPE" == "data_type5" ]]; then
            FILTER="${FILTERS_DT5[$MODEL]}"
        else
            FILTER="${FILTERS_DT9[$MODEL]}"
        fi

        for VARIANT in $VARIANTS; do
            # DT5 uses legacy path (no data_type subdir); DT9 adds data_type subdir
            if [[ "$DATA_TYPE" == "data_type5" ]]; then
                OUT_DIR="${OUTPUT_BASE}/${MODEL}/${VARIANT}"
            else
                OUT_DIR="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/${VARIANT}"
            fi

            if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
                echo "[SKIP] ${MODEL}/${DATA_TYPE}/${VARIANT} — already done"
                continue
            fi

            # Truncate job name to fit SLURM 20-char limit
            JOB_NAME="bw16_${MODEL:0:7}_${DATA_TYPE: -1}_${VARIANT}"
            CMD="sbatch \
                --export=ALL,MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIRS[$MODEL]},DATA_FILE_FILTER=${FILTER},VARIANT=${VARIANT},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
                --job-name=${JOB_NAME} \
                $WORKER"
            if $DRY_RUN; then
                echo "[DRY-RUN] $CMD"
            else
                JID=$(eval "$CMD" | awk '{print $NF}')
                echo "[SUBMITTED] ${MODEL}/${DATA_TYPE}/${VARIANT} → job $JID"
            fi
            ((TOTAL++)) || true
        done
    done
done
echo "Total: $TOTAL | Results: ${OUTPUT_BASE}/"
