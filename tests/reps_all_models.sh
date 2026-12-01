#!/bin/bash
# reps_all_models.sh — Extends Issue #12 to all 3 models
#
# Evaluates BSP data re-uploading reps ∈ {2, 3} for
# medsiglip-448, rad-dino, and vit-patch32-cls
# Pure QSVM trace q8, data_type9, seed_0.
#
# reps=1 baseline lives in qsvm_norm_comparison (already done).
# reps=2,3 run via reps_all_models_worker.sh and land in
# tests/reps_comparison/<model>/data_type9/reps{N}/seed_0/.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/reps_all_models.sh [--dry-run]
#
# Results: tests/reps_comparison/<model>/data_type9/reps{2,3}/seed_0/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/reps_comparison"
WORKER="tests/reps_all_models_worker.sh"
REPS_VALUES="2 3"
DATA_TYPE="data_type9"

declare -A MODEL_DATA_DIRS
MODEL_DATA_DIRS["medsiglip-448"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
MODEL_DATA_DIRS["rad-dino"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
MODEL_DATA_DIRS["vit-patch32-cls"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"

echo "=== Reps comparison — All Models (extends Issue #12) ==="
echo "  Models:    medsiglip-448  rad-dino  vit-patch32-cls"
echo "  Reps:      $REPS_VALUES"
echo "  Data type: $DATA_TYPE"
echo "  Output:    $OUTPUT_BASE/"
echo ""

TOTAL=0

for MODEL in "medsiglip-448" "rad-dino" "vit-patch32-cls"; do
    DATA_DIR="${MODEL_DATA_DIRS[$MODEL]}"

    for REPS in $REPS_VALUES; do
        OUT_DIR="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/reps${REPS}"
        SKIP_FILE="${OUT_DIR}/seed_0/metrics_summary.csv"

        if [[ -f "$SKIP_FILE" ]]; then
            echo "[SKIP] ${MODEL} reps=${REPS} — results already exist at $SKIP_FILE"
            continue
        fi

        # Truncate job name to fit SLURM 20-char limit
        JOB_NAME="reps8_${MODEL:0:8}_r${REPS}"
        CMD="sbatch \
            --export=ALL,REPS=${REPS},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
            --job-name=${JOB_NAME} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] ${MODEL} reps=${REPS}: $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] ${MODEL} reps=${REPS} → job $JID"
        fi
        ((TOTAL++)) || true
    done
done

echo ""
echo "Total jobs submitted: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
for MODEL in "medsiglip-448" "rad-dino" "vit-patch32-cls"; do
    for REPS in $REPS_VALUES; do
        echo "  ${MODEL} reps=${REPS}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/reps${REPS}/seed_0/metrics_summary.csv"
    done
done
