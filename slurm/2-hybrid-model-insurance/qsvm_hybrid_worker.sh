#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=250G
#SBATCH --time=06:00:00
#SBATCH --job-name=qsvm_hybrid
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
# NOTE: --ntasks and --gres are overridden by the launcher when --mpi-ranks > 1
# e.g. sbatch --ntasks=2 --gres=gpu:h100:2 qsvm_hybrid_worker.sh  (max 3 GPUs per partition)

#########################
### SIGNAL HANDLING   ###
#########################
trap 'echo "Signal received at $(date)"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1

### Environment Setup
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage

### Experiment configuration (all set via env vars from launcher)
QUBITS="${QUBITS:?ERROR: QUBITS not set}"
NORMALIZE_METHOD="${NORMALIZE_METHOD:?ERROR: NORMALIZE_METHOD not set}"
LABEL="${LABEL:?ERROR: LABEL not set}"
DATA_DIR="${DATA_DIR:?ERROR: DATA_DIR not set}"
MANIFEST="${MANIFEST:?ERROR: MANIFEST not set}"
ALPHA="${ALPHA:-0.5}"
CLASSICAL_KERNEL="${CLASSICAL_KERNEL:-rbf}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

### Resolve data type from manifest (line number = array task ID)
DATA_TYPE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [ -z "$DATA_TYPE" ]; then
    echo "ERROR: No entry at line $SLURM_ARRAY_TASK_ID in manifest $MANIFEST"
    exit 1
fi
DATA_PATH="${DATA_DIR}"
NUM_SEEDS="${NUM_SEEDS:-10}"

### Logging paths
LOG_DIR="slurm/2-hybrid-model-insurance/logs/${LABEL}/${NORMALIZE_METHOD}-q${QUBITS}"
LOG_FILE="${LOG_DIR}/${DATA_TYPE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_${DATA_TYPE}"

### Output path: {results_base}/{label}/{metric}/q{N}/{data_type}/
RESULTS_BASE="${RESULTS_BASE:-results-insurance-all}"
OUTPUT_DIR="${RESULTS_BASE}/${LABEL}/${NORMALIZE_METHOD}/q${QUBITS}/${DATA_TYPE}"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

### Logging
echo "========================================="
echo "Job started: $(date)"
echo "Node: $(hostname)"
echo "Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Label: $LABEL"
echo "Data type: $DATA_TYPE"
echo "Data path: $DATA_PATH"
echo "Qubits: $QUBITS"
echo "Alpha: $ALPHA"
echo "Classical kernel: $CLASSICAL_KERNEL"
echo "Normalize method: $NORMALIZE_METHOD"
echo "MPI ranks: ${SLURM_NTASKS:-1}"
echo "GPUs: ${SLURM_GPUS:-unknown}"
echo "Output dir: $OUTPUT_DIR"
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

# Check if data directory exists
if [ ! -d "$DATA_PATH" ]; then
    echo "ERROR: Data directory not found: $DATA_PATH"
    exit 1
fi

### Run Hybrid QSVM (multi-seed)
echo "Starting hybrid QSVM for $DATA_TYPE (up to $NUM_SEEDS seeds)..."

CMD="srun python -u scripts/qsvm_hybrid_insurance.py \
    --data_path \"$DATA_PATH\" \
    --data_type_filter \"$DATA_TYPE\" \
    --num_seeds $NUM_SEEDS \
    --output_dir \"$OUTPUT_DIR\" \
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
