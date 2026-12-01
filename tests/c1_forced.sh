#!/bin/bash
# c1_forced.sh — P2a + P2b: QSVM forced C=1 reruns for clean Tier 1 claims.
#
# P2a: medsiglip-448 q4 — current result used best_c=0.1, not strict C=1.
# P2b: rad-dino q6    — current result used best_c=10, not strict C=1.
#
# Both need clean C=1 runs to validate Tier 1 (untuned QSVM vs untuned SVM).
# Classical SVM baseline collapses at PCA-4/6 (F1=0) → C=1 QSVM should win.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/c1_forced.sh [--dry-run]
#
# Results: tests/c1_forced/<model>/data_type9/q{4,6}/seed_0/metrics_summary.csv

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/c1_forced"
WORKER="tests/c1_forced_worker.sh"

declare -A CONFIGS=(
    [medsiglip-448_q4]="medsiglip-448:4:/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds:data_type9"
    [rad-dino_q6]="rad-dino:6:/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds:data_type9"
)

echo "=== C=1 forced QSVM reruns — P2a + P2b ==="
echo "  P2a: medsiglip-448 q4 (prev best_c=0.1, need C=1)"
echo "  P2b: rad-dino q6    (prev best_c=10,  need C=1)"
echo "  Partition: mit_preemptable H200 246GB 2h"
echo "  Output: $OUTPUT_BASE/"
echo ""

for KEY in medsiglip-448_q4 rad-dino_q6; do
    IFS=':' read -r MODEL QUBITS DATA_DIR DATA_TYPE <<< "${CONFIGS[$KEY]}"

    OUT_CHECK="${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
    if [[ -f "$OUT_CHECK" ]]; then
        echo "[SKIP] ${MODEL} q${QUBITS} — result already exists at $OUT_CHECK"
        continue
    fi

    JOB_NAME="c1_${MODEL:0:5}_q${QUBITS}"
    CMD="sbatch \
        --export=ALL,QUBITS=${QUBITS},MODEL_LABEL=${MODEL},DATA_DIR=${DATA_DIR},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] ${MODEL} q${QUBITS}: $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] ${MODEL} q${QUBITS} C=1 → job $JID  (mit_preemptable H200 246G 2h)"
    fi
done

echo ""
echo "Results:"
for KEY in medsiglip-448_q4 rad-dino_q6; do
    IFS=':' read -r MODEL QUBITS DATA_DIR DATA_TYPE <<< "${CONFIGS[$KEY]}"
    echo "  ${MODEL} q${QUBITS}: ${OUTPUT_BASE}/${MODEL}/${DATA_TYPE}/q${QUBITS}/seed_0/metrics_summary.csv"
done
