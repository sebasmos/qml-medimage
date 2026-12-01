#!/bin/bash
# reps_comparison.sh — Issue #12 (data re-uploading, q8)
#
# Evaluates BSP data re-uploading reps ∈ {1, 2, 3} for
# medsiglip-448 Pure QSVM trace q8, data_type9, seed_0.
#
# reps=1 is the baseline already completed in qsvm_norm_comparison
# (tests/qsvm_norm_comparison/medsiglip-448/data_type9/trace/seed_0/).
# reps=2,3 run via reps_comparison_worker.sh and land in
# tests/reps_comparison/medsiglip-448/data_type9/reps{N}/seed_0/.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/reps_comparison.sh [--dry-run]
#
# Results: tests/reps_comparison/medsiglip-448/data_type9/reps{1,2,3}/seed_0/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/reps_comparison"
WORKER="tests/reps_comparison_worker.sh"
REPS_VALUES="1 2 3"
DATA_TYPE="data_type9"
MODEL_LABEL="medsiglip-448"

# reps=1 baseline lives in qsvm_norm_comparison (already done)
REPS1_BASELINE="tests/qsvm_norm_comparison/${MODEL_LABEL}/${DATA_TYPE}/trace/seed_0/metrics_summary.csv"

TOTAL=0
for REPS in $REPS_VALUES; do
    # reps=1: already done via qsvm_norm_comparison (trace, default reps=1)
    if [[ "$REPS" -eq 1 ]]; then
        if [[ -f "$REPS1_BASELINE" ]]; then
            echo "[SKIP] reps=1 — baseline already exists at $REPS1_BASELINE"
        else
            echo "[WARN] reps=1 baseline not found at $REPS1_BASELINE — submit manually if needed"
        fi
        continue
    fi

    OUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/reps${REPS}"

    if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
        echo "[SKIP] reps=${REPS} — results already exist at ${OUT_DIR}/seed_0/metrics_summary.csv"
        continue
    fi

    JOB_NAME="reps8_${REPS}"
    CMD="sbatch \
        --export=ALL,REPS=${REPS},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] reps=${REPS} → job $JID"
    fi
    ((TOTAL++)) || true
done

echo ""
echo "Total jobs submitted: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/reps{2,3}/seed_0/"
echo "Baseline:   $REPS1_BASELINE"
echo "Compare:    seed_0/metrics_summary.csv in each reps dir"
