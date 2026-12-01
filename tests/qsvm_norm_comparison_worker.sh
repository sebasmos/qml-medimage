#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=qsvm_norm_cmp
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Pure QSVM normalization comparison worker (Issue #19)
# VARIANT: none | trace | frobenius | cosine
# Required: MODEL_LABEL, DATA_DIR, DATA_FILE_FILTER, VARIANT, OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_FILE_FILTER="${DATA_FILE_FILTER:?}"
VARIANT="${VARIANT:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/qsvm_norm_comparison}"

# DT5 uses legacy path (no data_type subdir); DT9 adds data_type subdir
if [[ "${DATA_TYPE:-data_type5}" == "data_type5" ]]; then
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${VARIANT}"
else
    OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE:-data_type5}/${VARIANT}"
fi
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}/${DATA_TYPE:-data_type5}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${VARIANT}_${SLURM_JOB_ID}.log"

echo "=== Pure QSVM normalization comparison ===" | tee "$LOG"
echo "  Model:   $MODEL_LABEL"                     | tee -a "$LOG"
echo "  Variant: $VARIANT (--normalize_method $VARIANT)" | tee -a "$LOG"
echo "  Output:  $OUTPUT_DIR"                       | tee -a "$LOG"
date                                                 | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILE_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --normalize_method "$VARIANT" \
    --num_seeds        1 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
