#!/bin/bash
# qubit_sweep.sh — Issue #29: Qubit sweep (q4/q6) for fair dimensionality comparison.
#
# Runs Pure QSVM trace q8 BSP reps=1 at q4 and q6 for medsiglip-448 DT9.
# Uses the fast renew_operand path (~30min per job).
#
# Goal: Compare QSVM vs Classical SVM at the same PCA dimensionality.
# At q4: quantum maps R^4 → C^16; classical SVM uses only 4 features.
# At q6: quantum maps R^6 → C^64; classical SVM uses only 6 features.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/qubit_sweep.sh [--dry-run]
#
# Results: tests/qubit_sweep/<model>/data_type9/q{4,6}/seed_0/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qubit_sweep"
WORKER="tests/qubit_sweep_worker.sh"
DATA_TYPE="data_type9"
MODEL="medsiglip-448"
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"

echo "=== Qubit sweep — Issue #29 ==="
echo "  Model:    $MODEL"
echo "  Qubits:   4 6"
echo "  Data type: $DATA_TYPE"
echo "  Output:    $OUTPUT_BASE/"
echo ""

for QUBITS in 4 6; do
    OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
    if [[ -f "$OUT_CHECK" ]]; then
        echo "[SKIP] q${QUBITS} — results already exist at $OUT_CHECK"
        continue
    fi

    JOB_NAME="qsweep_q${QUBITS}"
    CMD="sbatch \
        --export=ALL,QUBITS=${QUBITS},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] q${QUBITS}: $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] q${QUBITS} → job $JID"
    fi
done

echo ""
echo "Results:"
for QUBITS in 4 6; do
    echo "  q${QUBITS}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
done
