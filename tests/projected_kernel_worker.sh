#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=proj_worker
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Projected quantum kernel worker — Issue #13.
# CPU-only: uses Qiskit Statevector (no GPU/cuQuantum needed).
# Required env vars: MODEL_LABEL, DATA_DIR, DATA_TYPE, OUTPUT_BASE

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
conda activate qml-medimage

MODEL_LABEL="${MODEL_LABEL:?}"
DATA_DIR="${DATA_DIR:?}"
DATA_TYPE="${DATA_TYPE:?}"
OUTPUT_BASE="${OUTPUT_BASE:-tests/projected_kernel}"

OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_LABEL}/${DATA_TYPE}"
LOG_DIR="${OUTPUT_BASE}/logs/${MODEL_LABEL}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
LOG="${LOG_DIR}/${DATA_TYPE}_${SLURM_JOB_ID}.log"

echo "=== Projected Quantum Kernel (Issue #13) ===" | tee "$LOG"
echo "  Model:     $MODEL_LABEL"                     | tee -a "$LOG"
echo "  Data type: $DATA_TYPE"                       | tee -a "$LOG"
echo "  Data dir:  $DATA_DIR"                        | tee -a "$LOG"
echo "  Output:    $OUTPUT_DIR"                      | tee -a "$LOG"
date                                                  | tee -a "$LOG"

python -u scripts/qsvm_projected_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_TYPE" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           8 \
    --gamma_values     0.5,1.0,2.0,5.0,10.0 \
    --c_values         0.01,0.1,1,10,100 \
    --num_seeds        1 \
    2>&1 | tee -a "$LOG"

echo "=== Done ===" | tee -a "$LOG"
date              | tee -a "$LOG"
