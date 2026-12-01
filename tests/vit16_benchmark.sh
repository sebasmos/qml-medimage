#!/bin/bash
# vit16_benchmark.sh — Issue #27
#
# vit-patch16-cls DT9 full QSVM benchmark.
# Submits Pure QSVM (q8 trace) and Hybrid QSVM (q8 trace + alpha sweep)
# to compare against vit-patch32 (0.744/0.744/0.739 acc).
#
# 2 GPU jobs: pure + hybrid (each 4h, 100G, 1×H100).
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/vit16_benchmark.sh [--dry-run]
#
# Results: tests/vit16_benchmark/vit-patch16-cls/data_type9/{pure,hybrid}/seed_0/metrics_summary.csv
# Logs:    tests/vit16_benchmark/logs/vit-patch16-cls/{pure,hybrid}_{job_id}.log

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/vit16_benchmark"
WORKER="tests/vit16_benchmark_worker.sh"
METHODS="pure hybrid"

TOTAL=0
for METHOD in $METHODS; do
    OUT_DIR="${OUTPUT_BASE}/vit-patch16-cls/data_type9/${METHOD}"

    if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
        echo "[SKIP] vit-patch16-cls/${METHOD} — results already exist"
        continue
    fi

    JOB_NAME="vit16_${METHOD}"
    CMD="sbatch \
        --export=ALL,METHOD=${METHOD},OUTPUT_BASE=${OUTPUT_BASE} \
        --job-name=${JOB_NAME} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] vit-patch16-cls/${METHOD} → job $JID"
    fi
    ((TOTAL++)) || true
done

echo ""
echo "Total jobs: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/vit-patch16-cls/data_type9/{pure,hybrid}/seed_0/metrics_summary.csv"
echo "Logs:       ${OUTPUT_BASE}/logs/vit-patch16-cls/"
