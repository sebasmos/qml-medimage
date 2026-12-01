#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=3
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:3
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=mpi_q16_ct
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# MPI q16 C-tuning worker — Issue #37 / #10-q16 revisit.
#
# Prior attempts:
#   - #10-q16: OOM at 100GB (1-GPU h100). Cancelled.
#   - #20: 400GB 1-GPU h100 succeeded: acc=0.718, F1=0.173 (worse than q8=0.756).
#
# This run: 3 MPI ranks × 3 H100 GPUs on one node. 400GB total RAM.
# MPI splits kernel-pair computation across ranks → ~3× lower per-rank memory.
# C-grid: 0.01,0.1,1,10,100 (C-tuning, unlike #20 which used C=1 only).
# All 3 models: medsiglip-448, rad-dino, vit-patch32-cls.
#
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_TYPE
# Optional env vars: OUTPUT_BASE (default: tests/mpi_q16_ctuning)

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_TYPE="${DATA_TYPE:-data_type9}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/mpi_q16_ctuning}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}/q16"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/q16_${SLURM_JOB_ID}.log"

echo "=== MPI q16 C-tuning — ${MODEL_LABEL} ===" | tee "$LOG"
echo "  Model:            $MODEL_LABEL"            | tee -a "$LOG"
echo "  Qubits:           16"                      | tee -a "$LOG"
echo "  Normalize method: trace"                   | tee -a "$LOG"
echo "  Data type:        $DATA_TYPE"              | tee -a "$LOG"
echo "  MPI ranks:        3 (ntasks=3)"            | tee -a "$LOG"
echo "  GPUs:             3 (h100)"                | tee -a "$LOG"
echo "  Memory:           400G"                    | tee -a "$LOG"
echo "  C grid:           0.01,0.1,1,10,100"       | tee -a "$LOG"
echo "  Prior q16 result: acc=0.718 F1=0.173 (C=1, #20 — worse than q8=0.756)" | tee -a "$LOG"
echo "  Data dir:         $DATA_DIR"               | tee -a "$LOG"
echo "  Output:           $OUTPUT_DIR"             | tee -a "$LOG"
date                                               | tee -a "$LOG"
echo ""                                            | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           16 \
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
