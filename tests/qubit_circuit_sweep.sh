#!/bin/bash
# qubit_circuit_sweep.sh — Issue #29 Step 3: q4 ZZ + q4 reps=2/3 (slow path, feasible at q4).
#
# Runs ZZFeatureMap and BSP reps=2/3 at q4 for medsiglip-448 DT9.
# At q4: ZZ has only C(4,2)=6 pairwise interactions, so the slow assign_parameters
# path finishes in ~2-4h (vs >45h at q8).
#
# Run ONLY AFTER confirming q4 BSP reps=1 acc >= 0.72 (see qubit_sweep.sh results).
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/qubit_circuit_sweep.sh [--dry-run]
#
# Results: tests/qubit_sweep/<model>/data_type9/q4_{bsp_r2,bsp_r3,zz_r1}/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/qubit_sweep"
WORKER="tests/qubit_circuit_worker.sh"
DATA_TYPE="data_type9"
MODEL="medsiglip-448"
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
QUBITS=4

echo "=== Qubit circuit sweep (q4 ZZ + reps) — Issue #29 Step 3 ==="
echo "  Model:    $MODEL"
echo "  Qubits:   $QUBITS"
echo "  Configs:  bsp_r2  bsp_r3  zz_r1"
echo "  Data type: $DATA_TYPE"
echo "  Output:    $OUTPUT_BASE/"
echo ""

# Configs: (CIRCUIT, REPS)
declare -a CONFIGS=("bsp 2" "bsp 3" "zz 1")

for CONFIG in "${CONFIGS[@]}"; do
    CIRCUIT=$(echo $CONFIG | awk '{print $1}')
    REPS=$(echo $CONFIG | awk '{print $2}')
    TAG="${CIRCUIT}_r${REPS}"

    OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}_${TAG}/seed_0/metrics_summary.csv"
    if [[ -f "$OUT_CHECK" ]]; then
        echo "[SKIP] q${QUBITS} ${TAG} — results already exist"
        continue
    fi

    JOB_NAME="q${QUBITS}_${CIRCUIT:0:3}r${REPS}"
    CMD="sbatch \
        --export=ALL,QUBITS=${QUBITS},CIRCUIT=${CIRCUIT},REPS=${REPS},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] q${QUBITS} ${TAG}: $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] q${QUBITS} ${TAG} → job $JID"
    fi
done

echo ""
echo "Results:"
for CONFIG in "${CONFIGS[@]}"; do
    CIRCUIT=$(echo $CONFIG | awk '{print $1}')
    REPS=$(echo $CONFIG | awk '{print $2}')
    TAG="${CIRCUIT}_r${REPS}"
    echo "  q${QUBITS} ${TAG}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}_${TAG}/seed_0/metrics_summary.csv"
done
