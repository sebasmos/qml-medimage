#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=250G
#SBATCH --time=48:00:00
#SBATCH --job-name=qsvm_hybrid
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=1-4
#########################
### SIGNAL HANDLING   ###
#########################
trap 'echo "Signal received at $(date)"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1
### Environment Setup
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage
### Experiment configuration
QUBITS=64
SIZE=1999
ALPHA=0.5
CLASSICAL_KERNEL=rbf
NORMALIZE_METHOD="cosine"
MAX_SAMPLES=""  # Set to empty string "" for full dataset
### Data files mapping (array index -> data_type)
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-1999/"
DATA_FILES=(
    ""  # index 0 unused (SLURM arrays are 1-indexed)
    "data_type5_insurance.pkl"
    "data_type9_insurance_2371rows.pkl"
    "data_type11_insurance_2371rows.pkl"
)
DATA_FILE="${DATA_FILES[$SLURM_ARRAY_TASK_ID]}"
DATA_PATH="${DATA_DIR}/${DATA_FILE}"
DATA_TYPE=$(echo "$DATA_FILE" | sed 's/_insurance.pkl//')
### Experiment naming
EXPERIMENT_NAME="qsvm_hybrid_q${QUBITS}_a${ALPHA}-${SIZE}"
LOG_DIR="slurm/${EXPERIMENT_NAME}"
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}_${DATA_TYPE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_${DATA_TYPE}"
# Create experiment log directory
mkdir -p "$LOG_DIR"
# Redirect EVERYTHING (stdout + stderr) to ONE file
exec > >(tee -a "$LOG_FILE") 2>&1
### Logging
echo "========================================="
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Data type: $DATA_TYPE"
echo "Data path: $DATA_PATH"
echo "Alpha: $ALPHA"
echo "Classical kernel: $CLASSICAL_KERNEL"
echo "Normalize method: $NORMALIZE_METHOD"
echo "Attempt: ${SLURM_RESTART_COUNT:-0}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Hybrid Quantum-Classical SVM"
echo "========================================="
# Check if already completed
if [ -f "$COMPLETION_FLAG" ]; then
    echo "Job for $DATA_TYPE already completed. Exiting."
    exit 0
fi
# Check if data file exists
if [ ! -f "$DATA_PATH" ]; then
    echo "ERROR: Data file not found: $DATA_PATH"
    exit 1
fi
### Run Hybrid QSVM
echo "Starting hybrid QSVM for $DATA_TYPE..."
# Build command with optional max_samples
CMD="python -u scripts/qsvm_hybrid_insurance.py \
    --data_path \"$DATA_PATH\" \
    --output_dir \"qsvm-models-all-${SIZE}-hybrid/qsvm_hybrid_q${QUBITS}_${DATA_TYPE}\" \
    --qubits $QUBITS \
    --alpha $ALPHA \
    --classical_kernel $CLASSICAL_KERNEL \
    --normalize_method $NORMALIZE_METHOD"
if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi
eval $CMD
PYTHON_EXIT=$?
if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "Hybrid QSVM $DATA_TYPE COMPLETED at: $(date)"
    echo "========================================="
else
    echo "Hybrid QSVM $DATA_TYPE failed with exit code $PYTHON_EXIT"
    exit 1
fi
