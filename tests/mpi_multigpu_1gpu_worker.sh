#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=mpi_1gpu_q8
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# MPI multi-GPU worker — 1-GPU baseline (Issue #15)
#
# Runs Pure QSVM trace q8 DT9 on medsiglip-448 with a single GPU / MPI rank.
# Used as the wall-time baseline for the 4-GPU speedup comparison.
#
# The underlying script (qsvm_cuda_embeddings_insurance.py) already has full
# MPI support: kernel matrix rows are distributed across ranks, so adding
# more GPUs yields proportional speedup with zero code changes.
#
# Config: medsiglip-448, Pure QSVM trace q8, data_type9, seed_0
# Required env vars: (none — all paths are hardcoded for reproducibility)
# Optional env vars: DATA_TYPE (default: data_type9)

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

DATA_TYPE="${DATA_TYPE:-data_type9}"
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
OUTPUT_DIR="tests/mpi_multigpu/medsiglip-448/1gpu"
LOG_DIR="${OUTPUT_DIR}/logs"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/mpi_1gpu_${SLURM_JOB_ID}.log"

echo "=== MPI multi-GPU: 1-GPU baseline ===" | tee "$LOG"
echo "  Model:            medsiglip-448"      | tee -a "$LOG"
echo "  Qubits:           8"                  | tee -a "$LOG"
echo "  Normalize method: trace"              | tee -a "$LOG"
echo "  Data type:        $DATA_TYPE"         | tee -a "$LOG"
echo "  MPI ranks:        1 (ntasks=1)"       | tee -a "$LOG"
echo "  GPUs:             1 (h100)"           | tee -a "$LOG"
echo "  Memory:           100G"               | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100" | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"          | tee -a "$LOG"
echo "  Output dir:       $OUTPUT_DIR"        | tee -a "$LOG"
date                                          | tee -a "$LOG"
echo ""                                       | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --normalize_method trace \
    --num_seeds        1 \
    --c_values         0.01,0.1,1,10,100 \
    2>&1 | tee -a "$LOG"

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
