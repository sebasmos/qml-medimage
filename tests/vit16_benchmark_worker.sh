#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=vit16_benchmark
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# vit-patch16-cls DT9 full QSVM benchmark worker — Issue #27.
# Runs one METHOD (pure or hybrid) for vit-patch16-cls.
# Required env vars: METHOD (pure | hybrid), OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

METHOD="${METHOD:?}"       # pure | hybrid
OUTPUT_BASE="${OUTPUT_BASE:?}"

DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings/20-seeds"
DATA_TYPE_FILTER="data_type9+cls_embedding"

OUTPUT_DIR="${OUTPUT_BASE}/vit-patch16-cls/data_type9"
LOG_DIR="${OUTPUT_BASE}/logs/vit-patch16-cls"
mkdir -p "${OUTPUT_DIR}/${METHOD}" "$LOG_DIR"
LOG="${LOG_DIR}/${METHOD}_${SLURM_JOB_ID}.log"

echo "=== vit-patch16-cls DT9 full QSVM benchmark (Issue #27) ===" | tee "$LOG"
echo "  Method:           $METHOD"                                   | tee -a "$LOG"
echo "  Model:            vit-patch16-cls"                           | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"                                 | tee -a "$LOG"
echo "  Data type filter: $DATA_TYPE_FILTER"                         | tee -a "$LOG"
echo "  Qubits:           8"                                         | tee -a "$LOG"
echo "  Normalize method: trace"                                      | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100"                         | tee -a "$LOG"
echo "  Output:           ${OUTPUT_DIR}/${METHOD}"                   | tee -a "$LOG"
date                                                                  | tee -a "$LOG"
echo ""                                                               | tee -a "$LOG"

if [[ "$METHOD" == "pure" ]]; then
    srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
        --data_path "$DATA_DIR" --data_type_filter "data_type9+cls_embedding" \
        --output_dir "$OUTPUT_DIR/pure" --qubits 8 \
        --normalize_method trace --c_values 0.01,0.1,1,10,100 --num_seeds 1 \
        2>&1 | tee -a "$LOG"
elif [[ "$METHOD" == "hybrid" ]]; then
    srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
        --data_path "$DATA_DIR" --data_type_filter "data_type9+cls_embedding" \
        --output_dir "$OUTPUT_DIR/hybrid" --qubits 8 \
        --use_hybrid --alpha_values "0.1,0.3,0.5,0.7,0.9,1.0" \
        --classical_kernel rbf --normalize_method trace \
        --c_values 0.01,0.1,1,10,100 --num_seeds 1 \
        2>&1 | tee -a "$LOG"
else
    echo "ERROR: METHOD must be 'pure' or 'hybrid', got: $METHOD" | tee -a "$LOG"
    exit 1
fi

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    RESULT_CSV="${OUTPUT_DIR}/${METHOD}/seed_0/metrics_summary.csv"
    if [[ -f "$RESULT_CSV" ]]; then
        echo "--- metrics_summary.csv ---" | tee -a "$LOG"
        cat "$RESULT_CSV" | tee -a "$LOG"
    fi
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
