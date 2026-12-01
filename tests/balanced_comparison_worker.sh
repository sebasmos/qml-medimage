#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=balanced_cmp
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Class-balance comparison worker.
# Runs one (model, variant) combo. Called by balanced_comparison.sh.
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_FILE_FILTER, VARIANT, OUTPUT_BASE
# VARIANT is either "unbalanced" or "balanced"

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_FILE_FILTER="${DATA_FILE_FILTER:?}"
VARIANT="${VARIANT:?}"   # unbalanced | balanced
OUTPUT_BASE="${OUTPUT_BASE:-tests/balanced_comparison}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${VARIANT}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${VARIANT}_${SLURM_JOB_ID}.log"

FLAGS=""
[[ "$VARIANT" == "balanced" ]] && FLAGS="--balanced"

echo "=== Class-balance comparison ===" | tee "$LOG"
echo "  Model:   $MODEL_LABEL"           | tee -a "$LOG"
echo "  Variant: $VARIANT (flags: ${FLAGS:-none})" | tee -a "$LOG"
echo "  Data:    $DATA_DIR (filter: $DATA_FILE_FILTER)" | tee -a "$LOG"
echo "  Output:  $OUTPUT_DIR"            | tee -a "$LOG"
date                                      | tee -a "$LOG"

srun python -u scripts/qsvm_hybrid_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILE_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --normalize_method trace \
    --num_seeds        1 \
    $FLAGS \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
