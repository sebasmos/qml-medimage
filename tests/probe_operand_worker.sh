#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=probe_operands
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

# Probe BSP reps=1/2/3 and ZZ operand index structure.
# Used to design renew_operand_reps() for the fast cuTensorNet path.
# Output written to tests/qubit_sweep/logs/probe_operands_<JOBID>.log

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage

module load miniforge/24.3.0-0
module load cuda/12.9.1
conda activate qml-medimage

LOG="tests/qubit_sweep/logs/probe_operands_${SLURM_JOB_ID}.log"
mkdir -p tests/qubit_sweep/logs

echo "=== probe_operand_offsets.py ===" | tee "$LOG"
date | tee -a "$LOG"
echo "" | tee -a "$LOG"

python -u scripts/probe_operand_offsets.py 2>&1 | tee -a "$LOG"

EXIT_CODE=${PIPESTATUS[0]}
echo "" | tee -a "$LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=== COMPLETED SUCCESSFULLY ===" | tee -a "$LOG"
else
    echo "=== FAILED (exit=$EXIT_CODE) ===" | tee -a "$LOG"
fi
date | tee -a "$LOG"
