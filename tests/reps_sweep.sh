#!/bin/bash
# reps_sweep.sh — Issue #12: BSP reps=2/3 at q4 and q8 for medsiglip-448 DT9.
#
# Uses the renew_operand_reps fast path (engineered this session).
# All jobs: mit_preemptable H200 246GB RAM 24h.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/reps_sweep.sh [--dry-run]
#
# Results: tests/reps_sweep/medsiglip-448/data_type9/q{4,8}_r{2,3}/seed_0/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/reps_sweep"
WORKER="tests/reps_sweep_worker.sh"
DATA_TYPE="data_type9"
MODEL="medsiglip-448"
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"

echo "=== BSP reps sweep — Issue #12 ==="
echo "  Model:     $MODEL"
echo "  Qubits:    4 8"
echo "  Reps:      2 3"
echo "  Partition: mit_preemptable H200 246GB 24h"
echo "  Data type: $DATA_TYPE"
echo "  Output:    $OUTPUT_BASE/"
echo ""

for QUBITS in 4 8; do
    for REPS in 2 3; do
        OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}_r${REPS}/seed_0/metrics_summary.csv"
        if [[ -f "$OUT_CHECK" ]]; then
            echo "[SKIP] q${QUBITS} reps=${REPS} — results already exist"
            continue
        fi

        JOB_NAME="reps_q${QUBITS}r${REPS}"
        CMD="sbatch \
            --export=ALL,QUBITS=${QUBITS},REPS=${REPS},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
            --job-name=${JOB_NAME} \
            $WORKER"

        if $DRY_RUN; then
            echo "[DRY-RUN] q${QUBITS} reps=${REPS}: $CMD"
        else
            JID=$(eval "$CMD" | awk '{print $NF}')
            echo "[SUBMITTED] q${QUBITS} reps=${REPS} → job $JID  (mit_preemptable H200 246G 24h)"
        fi
    done
done

echo ""
echo "Results:"
for QUBITS in 4 8; do
    for REPS in 2 3; do
        echo "  q${QUBITS} reps=${REPS}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}_r${REPS}/seed_0/metrics_summary.csv"
    done
done
