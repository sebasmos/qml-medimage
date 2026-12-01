#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --job-name=qsvm_gender
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

### Environment Setup
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage

### Experiment configuration (all set via env vars from launcher)
QUBITS="${QUBITS:?ERROR: QUBITS not set}"
LABEL="${LABEL:?ERROR: LABEL not set}"
DATA_DIR="${DATA_DIR:?ERROR: DATA_DIR not set}"
MANIFEST="${MANIFEST:?ERROR: MANIFEST not set}"

### Resolve data file from manifest (line number = array task ID)
DATA_FILE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MANIFEST")
if [ -z "$DATA_FILE" ]; then
    echo "ERROR: No entry at line $SLURM_ARRAY_TASK_ID in manifest $MANIFEST"
    exit 1
fi
DATA_PATH="${DATA_DIR}/${DATA_FILE}"
DATA_TYPE=$(echo "$DATA_FILE" | grep -o '^data_type[0-9]*')

### Logging paths
LOG_DIR="slurm/1-qsvm-grid-gender/logs/${LABEL}/q${QUBITS}"
LOG_FILE="${LOG_DIR}/${DATA_TYPE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_${DATA_TYPE}"

### Output path: {results_base}/{label}/q{N}/{data_type}/
RESULTS_BASE="${RESULTS_BASE:-results-gender-QSVM}"
OUTPUT_DIR="${RESULTS_BASE}/${LABEL}/q${QUBITS}/${DATA_TYPE}"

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
echo "Output dir: $OUTPUT_DIR"
echo "Partition: ${SLURM_JOB_PARTITION:-unknown}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Pure Quantum SVM - Gender (baseline)"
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

### Run QSVM baseline (Gender)
echo "Starting QSVM baseline (gender) for $DATA_TYPE..."

python -u scripts/qsvm_cuda_embeddings_gender.py \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --qubits $QUBITS

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "QSVM (Gender) $DATA_TYPE COMPLETED at: $(date)"
    echo "========================================="
else
    echo "QSVM (Gender) $DATA_TYPE failed with exit code $PYTHON_EXIT"
    exit 1
fi
