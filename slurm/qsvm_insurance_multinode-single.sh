#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --job-name=qsvm_single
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
module load openmpi/4.1.5
module load cuda/12.4.0
conda activate qml-medimage

### Experiment configuration
EXPERIMENT_NAME="qsvm_insurance_single_mpi"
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
echo "Nodes allocated: $SLURM_JOB_NUM_NODES"
echo "Tasks per node: $SLURM_NTASKS_PER_NODE"
echo "Total tasks: $SLURM_NTASKS"
echo "Node list: $SLURM_JOB_NODELIST"
echo "Attempt: ${SLURM_RESTART_COUNT:-0}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Quantum SVM Insurance Classification (Single File, Multi-Node MPI)"
echo "========================================="

# Check if already completed
if [ -f "$COMPLETION_FLAG" ]; then
    echo "Job already completed. Exiting."
    exit 0
fi

### Configuration - EDIT THESE ###
DATA_PATH="/orcd/pool/006/lceli_shared/DATASET/data-cleaned/data_type1_insurance.pkl"
OUTPUT_DIR="Results/qsvm_single_mpi"
QUBITS=2
SEED=42

echo "Configuration:"
echo "  Data path: $DATA_PATH"
echo "  Output dir: $OUTPUT_DIR"
echo "  Qubits: $QUBITS"
echo "  Seed: $SEED"
echo "========================================="

### Run QSVM Insurance Classification (Single File with MPI)
echo "Starting QSVM insurance classification (single file, multi-node MPI)..."

# Use srun for proper SLURM integration (preferred over mpirun)
srun --mpi=pmix python -u scripts/qsvm_cuda_embeddings_insurance_single.py \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --qubits "$QUBITS" \
    --seed "$SEED"

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "QSVM Insurance (Single) COMPLETED at: $(date)"
    echo "========================================="
else
    echo "QSVM Insurance (Single) failed with exit code $PYTHON_EXIT"
    exit 1
fi
