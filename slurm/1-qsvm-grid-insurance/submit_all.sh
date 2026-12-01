#!/bin/bash
# submit_all.sh - Submit pure QSVM grid for all 10 embeddings
#
# Submits q2,q4,q8 on L40S and q16 on H200 for each embedding.
# Total: 10 embeddings x 4 qubits x 3 data types = 120 jobs
#
# Usage:
#   bash slurm/1-qsvm-grid/submit_all.sh [--dry-run]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="${SCRIPT_DIR}/launch_qsvm_grid.sh"

DRY_RUN_FLAG=""
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN_FLAG="--dry-run"
fi

MEDCLIP_FILES="data_type5_insurance.pkl,data_type9_insurance_2371rows.pkl,data_type11_insurance_2371rows.pkl"

declare -A EMBEDDINGS
EMBEDDINGS[medclip-pca-100]="/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-100|${MEDCLIP_FILES}"
EMBEDDINGS[medclip-pca-500]="/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-500|${MEDCLIP_FILES}"
EMBEDDINGS[medclip-pca-1000]="/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1000|${MEDCLIP_FILES}"
EMBEDDINGS[medclip-pca-1999]="/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999|${MEDCLIP_FILES}"
EMBEDDINGS[medsiglip-448]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings|data_type5_n1999_seed0_medsiglip_448.parquet,data_type9_n2371_seed0_medsiglip_448.parquet,data_type11_n2371_seed0_medsiglip_448.parquet"
EMBEDDINGS[rad-dino]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings|data_type5_n1998_seed0_rad_dino.parquet,data_type9_n2370_seed0_rad_dino.parquet,data_type11_n2370_seed0_rad_dino.parquet"
EMBEDDINGS[vit-patch16-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings|data_type5_n1999_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet"
EMBEDDINGS[vit-patch16-gap]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings|data_type5_n1999_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch16_224_gap_embedding.parquet"
EMBEDDINGS[vit-patch32-cls]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings|data_type5_n1999_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_cls_embedding.parquet"
EMBEDDINGS[vit-patch32-gap]="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch32-224-embeddings|data_type5_n1999_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type9_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet,data_type11_n2371_seed0_vit_base_patch32_224_gap_embedding.parquet"

echo "============================================"
echo "Pure QSVM - Submit All 10 Embeddings"
echo "============================================"
echo ""

for LABEL in "${!EMBEDDINGS[@]}"; do
    IFS='|' read -r DATA_DIR FILES <<< "${EMBEDDINGS[$LABEL]}"

    echo ">>> ${LABEL}: q2,q4,q8 on L40S"
    bash "$LAUNCHER" \
        --data-dir "$DATA_DIR" \
        --label "$LABEL" \
        --files "$FILES" \
        --qubits "2,4,8" \
        --gres "gpu:l40s:1" \
        $DRY_RUN_FLAG
    echo ""

    echo ">>> ${LABEL}: q16 on H200"
    bash "$LAUNCHER" \
        --data-dir "$DATA_DIR" \
        --label "$LABEL" \
        --files "$FILES" \
        --qubits "16" \
        --gres "gpu:h200:1" \
        $DRY_RUN_FLAG
    echo ""
done

echo "============================================"
echo "All embeddings submitted!"
echo "============================================"
