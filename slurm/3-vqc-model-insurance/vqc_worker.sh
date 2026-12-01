#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=vqc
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

### Experiment configuration (all set via env vars from launcher)
PCA_FEATURES="${PCA_FEATURES:?ERROR: PCA_FEATURES not set}"
REPS="${REPS:?ERROR: REPS not set}"
LABEL="${LABEL:?ERROR: LABEL not set}"
DATA_DIR="${DATA_DIR:?ERROR: DATA_DIR not set}"
MANIFEST="${MANIFEST:?ERROR: MANIFEST not set}"
MAXITER="${MAXITER:-300}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
NUM_BATCH="${NUM_BATCH:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
ANSATZ="${ANSATZ:-RealAmplitudes}"
ENTANGLEMENT="${ENTANGLEMENT:-circular}"

### Resolve data type from manifest (line number = array task ID)
DATA_TYPE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [ -z "$DATA_TYPE" ]; then
    echo "ERROR: No entry at line $SLURM_ARRAY_TASK_ID in manifest $MANIFEST"
    exit 1
fi
DATA_PATH="${DATA_DIR}"
NUM_SEEDS="${NUM_SEEDS:-10}"

### Logging paths
LOG_DIR="slurm/3-vqc-model-insurance/logs/${LABEL}/pca${PCA_FEATURES}-reps${REPS}"
LOG_FILE="${LOG_DIR}/${DATA_TYPE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_${DATA_TYPE}"

### Output path: {results_base}/{label}/pca{N}/reps{R}/{data_type}/
RESULTS_BASE="${RESULTS_BASE:-results-insurance-all}"
OUTPUT_DIR="${RESULTS_BASE}/${LABEL}/pca${PCA_FEATURES}/reps${REPS}/${DATA_TYPE}"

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
echo "PCA features: $PCA_FEATURES"
echo "Reps: $REPS"
echo "Maxiter: $MAXITER"
echo "Epochs: $NUM_EPOCHS"
echo "Batches: $NUM_BATCH"
echo "Ansatz: $ANSATZ"
echo "Entanglement: $ENTANGLEMENT"
echo "Output dir: $OUTPUT_DIR"
echo "Attempt: ${SLURM_RESTART_COUNT:-0}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Variational Quantum Classifier (VQC)"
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

### Run VQC (multi-seed)
echo "Starting VQC for $DATA_TYPE (up to $NUM_SEEDS seeds)..."

CMD="python -u scripts/VQC_.py \
    --data_path \"$DATA_PATH\" \
    --data_type_filter \"$DATA_TYPE\" \
    --num_seeds $NUM_SEEDS \
    --output_dir \"$OUTPUT_DIR\" \
    --pca_features $PCA_FEATURES \
    --reps $REPS \
    --maxiter $MAXITER \
    --num_epochs $NUM_EPOCHS \
    --num_batch $NUM_BATCH \
    --ansatz $ANSATZ \
    --entanglement $ENTANGLEMENT"

if [ -n "$MAX_SAMPLES" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

eval $CMD
PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "VQC $DATA_TYPE COMPLETED at: $(date)"
    echo "========================================="
else
    echo "VQC $DATA_TYPE failed with exit code $PYTHON_EXIT"
    exit 1
fi
