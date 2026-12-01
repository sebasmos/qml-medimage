#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --job-name=qsvm_norm_raddino
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

#########################
### SIGNAL HANDLING   ###
#########################
trap 'echo "Signal received at $(date)"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1

### Environment Setup
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage

### Configuration (set via env or defaults)
QUBITS="${QUBITS:-2}"
NORM="${NORM:-none}"
MODEL="rad-dino"
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings/20-seeds"
DATA_FILTER="data_type9"
OUTPUT_DIR="tests/mpi_q23_norm_ablation/${MODEL}/data_type9/q${QUBITS}/norm_${NORM}"
LOG_DIR="tests/mpi_q23_norm_ablation/logs/${MODEL}"
LOG_FILE="${LOG_DIR}/q${QUBITS}_norm_${NORM}_${SLURM_JOB_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_q${QUBITS}_${NORM}"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Normalization ablation (single GPU) — ${MODEL} q${QUBITS} norm=${NORM} ==="
echo "  Model:            ${MODEL}"
echo "  Qubits:           ${QUBITS}"
echo "  Normalize method: ${NORM}"
echo "  Data type:        ${DATA_FILTER}"
echo "  Goal:             determine if trace normalization causes q2/q3 accuracy drop"
echo "  Prior result:     q2 trace acc=0.684/F1=0.176, q3 trace acc=0.688/F1=0.315"
echo "  Data dir:         ${DATA_DIR}"
echo "  Output:           ${OUTPUT_DIR}"
date

if [ -f "$COMPLETION_FLAG" ]; then
    echo "Job already completed. Exiting."
    exit 0
fi

python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path      "$DATA_DIR" \
    --data_type_filter "$DATA_FILTER" \
    --output_dir     "$OUTPUT_DIR" \
    --qubits         "$QUBITS" \
    --normalize_method "$NORM" \
    --c_values       "1.0" \
    --num_seeds      1 \
    --single_mode

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "=== COMPLETED q${QUBITS} norm=${NORM} at $(date) ==="
else
    echo "FAILED with exit code $PYTHON_EXIT"
    exit 1
fi
