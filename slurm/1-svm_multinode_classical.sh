#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=250G
#SBATCH --time=48:00:00
#SBATCH --job-name=svm_multirun
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --array=1-11

#########################
### SIGNAL HANDLING   ###
#########################
trap 'echo "Signal received at $(date)"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1

### Environment Setup
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage

### Experiment configuration (easy to change for different runs)
PCA_COMPONENTS=2  # Set PCA components (analogous to qubits in QSVM)
SIZE=500
MAX_SAMPLES=""     # Set to empty string "" for full dataset

### Data files mapping (array index -> data_type)
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/data-cleaned-pca-500"
DATA_FILES=(
    ""  # index 0 unused (SLURM arrays are 1-indexed)
    "data_type1_insurance.pkl"
    "data_type5_insurance.pkl"
    "data_type9_insurance.pkl"
    "data_type11_insurance.pkl"
)
# DATA_FILES=(
#     ""  # index 0 unused (SLURM arrays are 1-indexed)
#     "data_type1_insurance.pkl"
#     "data_type2_insurance.pkl"
#     "data_type3_insurance.pkl"
#     "data_type4_insurance.pkl"
#     "data_type5_insurance.pkl"
#     "data_type6_insurance.pkl"
#     "data_type7_insurance.pkl"
#     "data_type8_insurance.pkl"
#     "data_type9_insurance.pkl"
#     "data_type10_insurance.pkl"
#     "data_type11_insurance.pkl"
# )

DATA_FILE="${DATA_FILES[$SLURM_ARRAY_TASK_ID]}"
DATA_PATH="${DATA_DIR}/${DATA_FILE}"
DATA_TYPE=$(echo "$DATA_FILE" | sed 's/_insurance.pkl//')

### Experiment naming (includes PCA components for easy identification)
EXPERIMENT_NAME="svm_pca${PCA_COMPONENTS}_multirun_${SIZE}"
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
echo "Attempt: ${SLURM_RESTART_COUNT:-0}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Classical SVM Insurance Classification"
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

### Run Classical SVM Insurance Classification
echo "Starting Classical SVM insurance classification for $DATA_TYPE..."

# Build command with PCA components
CMD="python -u scripts/svm_insurance_single.py \
    --data_path \"$DATA_PATH\" \
    --output_dir \"svm-models-all-${SIZE}/svm_pca${PCA_COMPONENTS}_${DATA_TYPE}\" \
    --pca_components $PCA_COMPONENTS"

eval $CMD

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "SVM $DATA_TYPE COMPLETED at: $(date)"
    echo "========================================="
else
    echo "SVM $DATA_TYPE failed with exit code $PYTHON_EXIT"
    exit 1
fi
