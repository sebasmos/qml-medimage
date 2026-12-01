#!/bin/bash
# reps_comparison_q16.sh — Issue #12 (data re-uploading)
#
# Evaluates BSP data re-uploading reps ∈ {1, 2, 3} for medsiglip-448 Hybrid QSVM q16.
# Targets medsiglip-448 DT9 (best model+split) with reps=1 as baseline.
# 3 jobs × q16, 8h wall (ZZ-equivalent depth for reps=2/3).
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/reps_comparison_q16.sh [--dry-run]
#
# Results: tests/reps_comparison_q16/medsiglip-448/data_type9/reps{1,2,3}/seed_0/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/reps_comparison_q16"
WORKER="tests/reps_comparison_worker_q16.sh"
REPS_VALUES="1 2 3"
DATA_TYPE="data_type9"
MODEL_LABEL="medsiglip-448"

TOTAL=0
for REPS in $REPS_VALUES; do
    OUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/reps${REPS}"

    if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
        echo "[SKIP] reps=${REPS} — results already exist"
        continue
    fi

    JOB_NAME="reps16_${MODEL_LABEL:0:8}_${REPS}"
    CMD="sbatch \
        --export=ALL,REPS=${REPS},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE},MODEL_LABEL=${MODEL_LABEL} \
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
echo "Total jobs: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
echo "Compare:    seed_0/metrics_summary.csv in each reps dir"
