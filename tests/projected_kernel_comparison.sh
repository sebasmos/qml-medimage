#!/bin/bash
# projected_kernel_comparison.sh — Issue #13 (Projected Quantum Kernel)
#
# Tests projected kernel (Huang et al. 2021) on 3 models, DT9, medsiglip priority.
# gamma grid {0.5, 1.0, 2.0, 5.0, 10.0}, C grid {0.01, 0.1, 1, 10, 100}.
# CPU-only (no GPU needed). 3 jobs x ~30min.
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/projected_kernel_comparison.sh [--dry-run]
#
# Results: tests/projected_kernel/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

OUTPUT_BASE="tests/projected_kernel"
WORKER="tests/projected_kernel_worker.sh"
DATA_TYPE="data_type9"

declare -A MODELS
MODELS["medsiglip-448"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
MODELS["rad-dino"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
MODELS["vit-patch32-cls"]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings/20-seeds"

TOTAL=0
for MODEL_LABEL in "${!MODELS[@]}"; do
    DATA_DIR="${MODELS[$MODEL_LABEL]}"
    OUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"

    if [[ -f "${OUT_DIR}/seed_0/metrics_summary.csv" ]]; then
        echo "[SKIP] ${MODEL_LABEL} — results exist"
        continue
    fi

    CMD="sbatch \
        --export=ALL,MODEL_LABEL=${MODEL_LABEL},DATA_DIR=${DATA_DIR},DATA_TYPE=${DATA_TYPE},OUTPUT_BASE=${OUTPUT_BASE} \
        --job-name=proj_${MODEL_LABEL:0:8} \
        $WORKER"

    if $DRY_RUN; then
        echo "[DRY-RUN] $CMD"
    else
        JID=$(eval "$CMD" | awk '{print $NF}')
        echo "[SUBMITTED] ${MODEL_LABEL} → job $JID"
    fi
    ((TOTAL++)) || true
done

echo ""
echo "Total jobs: $TOTAL"
echo "Results:    ${OUTPUT_BASE}/"
