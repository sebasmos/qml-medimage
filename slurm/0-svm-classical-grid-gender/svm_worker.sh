#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=svm_gender
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

### Environment Setup
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage

### Experiment configuration (all set via env vars from launcher)
PCA_COMPONENTS="${PCA_COMPONENTS:?ERROR: PCA_COMPONENTS not set}"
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
LOG_DIR="slurm/0-svm-classical-grid-gender/logs/${LABEL}/pca${PCA_COMPONENTS}"
LOG_FILE="${LOG_DIR}/${DATA_TYPE}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_${DATA_TYPE}"

### Output path: classical-svm-gender/{label}/pca{N}/{data_type}/
OUTPUT_DIR="classical-svm-gender/${LABEL}/pca${PCA_COMPONENTS}/${DATA_TYPE}"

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
echo "PCA components: $PCA_COMPONENTS"
echo "Output dir: $OUTPUT_DIR"
echo "Attempt: ${SLURM_RESTART_COUNT:-0}"
echo "Log file: $LOG_FILE"
echo "========================================="
echo "Running: Classical SVM (Gender)"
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

### Run Classical SVM (Gender)
echo "Starting classical SVM (gender) for $DATA_TYPE..."

python -u scripts/svm_gender_single.py \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --pca_components $PCA_COMPONENTS

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "========================================="
    echo "SVM (Gender) $DATA_TYPE COMPLETED at: $(date)"
    echo "========================================="
else
    echo "SVM (Gender) $DATA_TYPE failed with exit code $PYTHON_EXIT"
    exit 1
fi
