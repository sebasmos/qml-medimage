#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --job-name=projected_q16_medsig
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --requeue
#SBATCH --signal=B:USR1@120

#########################
### SIGNAL HANDLING   ###
#########################
trap 'echo "Signal received at $(date)"; scontrol requeue $SLURM_JOB_ID; exit 0' USR1

### Environment Setup (CPU only — no GPU needed for projected kernel)
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage

### Configuration
MODEL="medsiglip-448"
QUBITS=16
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds"
DATA_FILTER="data_type9"
OUTPUT_DIR="tests/projected_q16_medsig"
LOG_DIR="tests/projected_q16_medsig/logs"
LOG_FILE="${LOG_DIR}/projected_q${QUBITS}_${SLURM_JOB_ID}.log"
COMPLETION_FLAG="${LOG_DIR}/.completed_q${QUBITS}"

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Projected Quantum Kernel q16 — ${MODEL} ==="
echo "  Model:      ${MODEL}"
echo "  Qubits:     ${QUBITS}"
echo "  Kernel:     Projected (Pauli-Z expectations, O(N) evals)"
echo "  Goal:       Test if projected kernel avoids fidelity-kernel concentration at q=16"
echo "  Prior:      Fidelity QSVM q16 F1=0.173 (collapsed). Fidelity q8=0.756 (peak)."
echo "  Hypothesis: Projected kernel O(N) avoids exponential concentration → F1 recovery"
echo "  Data dir:   ${DATA_DIR}"
echo "  Output:     ${OUTPUT_DIR}"
date

if [ -f "$COMPLETION_FLAG" ]; then
    echo "Job already completed. Exiting."
    exit 0
fi

python -u scripts/qsvm_projected_insurance.py \
    --data_path        "$DATA_DIR" \
    --data_type_filter "$DATA_FILTER" \
    --output_dir       "$OUTPUT_DIR" \
    --qubits           $QUBITS \
    --gamma_values     "0.5,1.0,2.0,5.0,10.0" \
    --c_values         "0.01,0.1,1,10,100" \
    --num_seeds        1

PYTHON_EXIT=$?

if [ $PYTHON_EXIT -eq 0 ]; then
    touch "$COMPLETION_FLAG"
    echo "=== Projected q${QUBITS} COMPLETED at $(date) ==="
else
    echo "FAILED with exit code $PYTHON_EXIT"
    exit 1
fi
