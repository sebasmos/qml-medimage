#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=c_expand_worker
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# C-expansion worker — Issue #22.
# Extends C grid to {0.001, 0.01, 0.1, 1, 10, 100, 1000} for
# medsiglip-448 q8 DT9, both Pure QSVM and Hybrid QSVM (trace).
#
# Required env vars: METHOD (pure|hybrid), OUTPUT_BASE, DATA_TYPE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

METHOD="${METHOD:?}"          # pure | hybrid
OUTPUT_BASE="${OUTPUT_BASE:?}"
DATA_TYPE="${DATA_TYPE:-data_type9}"

DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"

OUTPUT_DIR="${OUTPUT_BASE}/medsiglip-448/${DATA_TYPE}/${METHOD}"
LOG_DIR="${OUTPUT_BASE}/logs/medsiglip-448/${DATA_TYPE}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${METHOD}_${SLURM_JOB_ID}.log"

echo "=== C-expansion (Issue #22) ===" | tee "$LOG"
echo "  Method:           $METHOD"      | tee -a "$LOG"
echo "  Model:            medsiglip-448" | tee -a "$LOG"
echo "  Data type:        $DATA_TYPE"   | tee -a "$LOG"
echo "  Qubits:           8"            | tee -a "$LOG"
echo "  Normalize method: trace"         | tee -a "$LOG"
echo "  C grid:           0.001,0.01,0.1,1,10,100,1000" | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"    | tee -a "$LOG"
echo "  Output:           $OUTPUT_DIR"  | tee -a "$LOG"
date                                     | tee -a "$LOG"
echo ""                                  | tee -a "$LOG"

if [[ "$METHOD" == "pure" ]]; then
    srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
        --data_path        "$DATA_DIR" \
        --data_type_filter "$DATA_TYPE" \
        --output_dir       "$OUTPUT_DIR" \
        --qubits           8 \
        --normalize_method trace \
        --c_values         0.001,0.01,0.1,1,10,100,1000 \
        --num_seeds        1 \
        2>&1 | tee -a "$LOG"
elif [[ "$METHOD" == "hybrid" ]]; then
    srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
        --data_path        "$DATA_DIR" \
        --data_type_filter "$DATA_TYPE" \
        --output_dir       "$OUTPUT_DIR" \
        --qubits           8 \
        --use_hybrid \
        --alpha            0.5 \
        --classical_kernel rbf \
        --normalize_method trace \
        --c_values         0.001,0.01,0.1,1,10,100,1000 \
        --num_seeds        1 \
        2>&1 | tee -a "$LOG"
else
    echo "ERROR: METHOD must be 'pure' or 'hybrid', got: '$METHOD'" | tee -a "$LOG"
    exit 1
fi

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
    if [[ -f "$OUTPUT_DIR/seed_0/metrics_summary.csv" ]]; then
        echo "--- metrics_summary.csv ---" | tee -a "$LOG"
        cat "$OUTPUT_DIR/seed_0/metrics_summary.csv" | tee -a "$LOG"
    fi
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
