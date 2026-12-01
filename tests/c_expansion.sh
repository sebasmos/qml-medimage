#!/bin/bash
# c_expansion.sh — Issue #22 (C-grid expansion)
#
# Extends C grid to {0.001, 0.01, 0.1, 1, 10, 100, 1000} for
# medsiglip-448 Pure QSVM and Hybrid QSVM, trace q8, data_type9, seed_0.
#
# 2 jobs total: METHOD=pure and METHOD=hybrid.
# Skip if results already exist.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/c_expansion.sh [--dry-run]
#
# Results: tests/c_expansion/medsiglip-448/data_type9/{pure,hybrid}/seed_0/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/c_expansion"
WORKER="tests/c_expansion_worker.sh"
DATA_TYPE="data_type9"
METHODS="pure hybrid"

TOTAL=0
for METHOD in $METHODS; do
    OUT_DIR="${OUTPUT_BASE}/medsiglip-448/${DATA_TYPE}/${METHOD}"

    if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
        echo "[SKIP] METHOD=${METHOD} — results already exist at ${OUT_DIR}/seed_0/metrics_summary.csv"
        continue
    fi

    JOB_NAME="cexp_${METHOD}"
    CMD="sbatch \
        --export=ALL,METHOD=${METHOD},OUTPUT_BASE=${OUTPUT_BASE},DATA_TYPE=${DATA_TYPE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] METHOD=${METHOD} → job $JID"
    fi
    ((TOTAL++)) || true
done

echo ""
echo "Total jobs submitted: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/medsiglip-448/${DATA_TYPE}/{pure,hybrid}/seed_0/"
echo "Compare:    seed_0/metrics_summary.csv in each method dir"
