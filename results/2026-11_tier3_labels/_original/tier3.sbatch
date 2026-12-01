#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=tier3
#SBATCH --array=0-14
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_tier3_labels/logs/tier3_%A_%a.log
# Experiment C: one task = one (model, q) of 3 models x 5 q, seeds 0-9 inside the task.
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) attempt=${SLURM_RESTART_COUNT:-0}"
python -u results/2026-11_tier3_labels/tier3_multiseed.py --index "$SLURM_ARRAY_TASK_ID" --seeds 0-9 \
    --out results/2026-11_tier3_labels/parts --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
