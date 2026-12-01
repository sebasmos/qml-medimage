#!/bin/bash
# qubit_sweep_extended.sh — Extended qubit sweep: q2/q3/q5 for all 3 models.
#
# Maps the transition point where classical SVM recovers from collapse.
# Already ran q4/q6/q8 via qubit_sweep_worker.sh. This fills in q2/q3/q5.
#
# Uses c1_forced_worker.sh (C=1 forced, H200 246G) for fair Tier 1 comparison.
# All jobs: Pure QSVM trace BSP reps=1 C=1, data_type9, 1 seed.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/qubit_sweep_extended.sh [--dry-run]
#
# Results: tests/qubit_sweep_extended/<model>/<data_type>/q{2,3,5}/seed_0/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qubit_sweep_extended"
WORKER="tests/c1_forced_worker.sh"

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

echo "=== Extended qubit sweep (q2/q3/q5) — map transition point ==="
echo "  Models:   medsiglip-448  rad-dino  vit-patch32-cls"
echo "  Qubits:   2  3  5"
echo "  C:        1 (forced, Tier 1 framework)"
echo "  Worker:   $WORKER"
echo "  Output:   $OUTPUT_BASE/"
echo ""

SUBMITTED_JOBS=()

for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
    DATA_DIR="${DATA_DIRS[$MODEL]}"
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for QUBITS in 2 3 5; do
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
            SUBMITTED_JOBS+=("${MODEL}_q${QUBITS}:${JID}")
        fi
    done
done

echo ""
echo "Results will appear at:"
for MODEL in medsiglip-448 rad-dino vit-patch32-cls; do
    DATA_TYPE="${DATA_TYPES[$MODEL]}"
    for QUBITS in 2 3 5; do
        echo "  ${MODEL} q${QUBITS}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
    done
done

if [[ ${#SUBMITTED_JOBS[@]} -gt 0 ]]; then
    echo ""
    echo "Submitted job IDs:"
    for entry in "${SUBMITTED_JOBS[@]}"; do
        echo "  $entry"
    done
fi
