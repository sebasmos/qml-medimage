#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=hybrid_linear
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Hybrid QSVM with linear classical kernel (Issue #25).
# Motivation: best classical SVM uses linear kernel (0.773 acc); current Hybrid
# uses rbf. Switching to linear classical component may capture both quantum and
# best-classical signal.
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_TYPE, OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_TYPE="${DATA_TYPE:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/hybrid_linear}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${DATA_TYPE}_${SLURM_JOB_ID}.log"

# Derive data file filter from model and data type
case "$MODEL_LABEL" in
    vit-patch32-cls)
        DATA_FILE_FILTER="${DATA_TYPE}+cls_embedding"
        ;;
    *)
        DATA_FILE_FILTER="${DATA_TYPE}"
        ;;
esac

echo "=== Hybrid QSVM with linear classical kernel (Issue #25) ===" | tee "$LOG"
echo "  Model:           $MODEL_LABEL"                               | tee -a "$LOG"
echo "  Data type:       $DATA_TYPE"                                 | tee -a "$LOG"
echo "  Data dir:        $DATA_DIR"                                  | tee -a "$LOG"
echo "  Filter:          $DATA_FILE_FILTER"                          | tee -a "$LOG"
echo "  Output:          $OUTPUT_DIR"                                | tee -a "$LOG"
echo "  classical_kernel: linear"                                    | tee -a "$LOG"
echo "  α values:        0.1,0.3,0.5,0.7,0.9,1.0"                  | tee -a "$LOG"
date                                                                  | tee -a "$LOG"

srun python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILE_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --use_hybrid \
    --alpha_values     "0.1,0.3,0.5,0.7,0.9,1.0" \
    --classical_kernel linear \
    --normalize_method trace \
    --c_values         0.01,0.1,1,10,100 \
    --num_seeds        1 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
