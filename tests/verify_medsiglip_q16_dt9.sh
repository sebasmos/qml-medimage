#!/bin/bash
# verify_medsiglip_q16_dt9.sh — Orchestrator
#
# Submits the q16 medsiglip-448 trace DT9 verification experiment.
# Skips submission if a completed result already exists.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/verify_medsiglip_q16_dt9.sh [--dry-run]

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

RESULT_FILE="tests/verify_q16_medsiglip/seed_0/metrics_summary.csv"
WORKER="tests/verify_medsiglip_q16_dt9_worker.sh"

echo "=== Verify medsiglip-448 q=16 trace DT9 (orchestrator) ==="

# Check for existing result
if [[ -f "$RESULT_FILE" ]]; then
    echo "Result already exists: $RESULT_FILE"
    echo "Contents:"
    cat "$RESULT_FILE"
    echo ""
    echo "Nothing to submit. Delete $RESULT_FILE to re-run."
    exit 0
fi

echo "No existing result found at $RESULT_FILE"
echo "Submitting verification job..."

if [[ "$DRY_RUN" == "true" ]]; then
    echo "[DRY RUN] Would submit: sbatch $WORKER"
    echo "[DRY RUN] Worker config: partition=mit_preemptable, mem=400G, gpu=h100:1, time=12h"
    exit 0
fi

JOB=$(sbatch --parsable "$WORKER")
echo "Submitted job ID: $JOB"
echo "Log will appear at: tests/verify_q16_medsiglip/logs/verify_${JOB}.log"
echo "Monitor with: squeue -j $JOB"
echo "Check output:  cat tests/verify_q16_medsiglip/logs/verify_${JOB}.log"
