#!/bin/bash
# qubit_sweep_models.sh — Issue #29 extension: q4/q6 QSVM for rad-dino + vit-patch32-cls.
#
# Runs Pure QSVM trace BSP reps=1 at q4 and q6 for rad-dino and vit-patch32-cls.
# Extends the fair dimensionality comparison beyond medsiglip-448.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/qubit_sweep_models.sh [--dry-run]
#
# Results: tests/qubit_sweep/<model>/data_type9/q{4,6}/seed_0/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qubit_sweep"
WORKER="tests/qubit_sweep_worker.sh"

declare -A DATA_DIRS=(
    [rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
    [vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"
)
declare -A DATA_TYPES=(
    [rad-dino]="data_type9"
    [vit-patch32-cls]="data_type9+cls_embedding"
)

echo "=== Qubit sweep (multi-model) — Issue #29 extension ==="
echo "  Models:   rad-dino  vit-patch32-cls"
echo "  Qubits:   4  6"
echo "  Output:   $OUTPUT_BASE/"
echo ""

for MODEL in rad-dino vit-patch32-cls; do
    DATA_DIR="${DATA_DIRS[$MODEL]}"
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for QUBITS in 4 6; do
        OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
        if [[ -f "$OUT_CHECK" ]]; then
            echo "[SKIP] ${MODEL} q${QUBITS} — results already exist"
            continue
        fi

        JOB_NAME="${MODEL:0:6}_q${QUBITS}"
        CMD="sbatch \
            --export=ALL,QUBITS=${QUBITS},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
            --job-name=${JOB_NAME} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] ${MODEL} q${QUBITS}: $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] ${MODEL} q${QUBITS} → job $JID"
        fi
    done
done

echo ""
echo "Results:"
for MODEL in rad-dino vit-patch32-cls; do
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for QUBITS in 4 6; do
        echo "  ${MODEL} q${QUBITS}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
    done
done
