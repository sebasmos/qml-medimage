#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --time=48:00:00
#SBATCH --mem=250G
#SBATCH --job-name=qsvm_insurance_single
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
conda activate qml-medimage
module load cuda/12.4.0

### Experiment configuration
QUBITS=2
MAX_SAMPLES=100
EXPERIMENT_NAME="qsvm_insurance_q${QUBITS}_n${MAX_SAMPLES}"
LOG_DIR="slurm/${EXPERIMENT_NAME}"
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}_${SLURM_JOB_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed"

# Create experiment log directory
mkdir -p "$LOG_DIR"

# Redirect EVERYTHING (stdout + stderr) to ONE file
exec > >(tee -a "$LOG_FILE") 2>&1

### Logging
echo "========================================="
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Attempt: ${SLURM_RESTART_COUNT:-0}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Quantum SVM Insurance Classification (Single Node)"
echo "========================================="

# Check if already completed
if [ -f "$COMPLETION_FLAG" ]; then
    echo "Job already completed. Exiting."
    exit 0
fi

### Run QSVM Insurance Classification (Single Node - No MPI)
echo "Starting QSVM insurance classification (single node)..."

python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path /orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-100/data_type1_insurance.pkl  \
    --output_dir "Results/qsvm_insurance_q${QUBITS}_n${MAX_SAMPLES}" \
    --qubits $QUBITS \
    --max_samples $MAX_SAMPLES \
    --single_mode

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "QSVM Insurance COMPLETED at: $(date)"
    echo "========================================="
else
    echo "QSVM Insurance failed with exit code $PYTHON_EXIT"
    exit 1
fi
