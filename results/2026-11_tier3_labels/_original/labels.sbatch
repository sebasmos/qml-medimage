#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=labels
#SBATCH --array=0-29
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_tier3_labels/logs/labels_%A_%a.log
# Experiment G: one task = one (model, q, label) of 2 models x 3 q x 5 labels, seeds 0-4 inside the task.
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) attempt=${SLURM_RESTART_COUNT:-0}"
python -u results/2026-11_tier3_labels/labels_multiseed.py --index "$SLURM_ARRAY_TASK_ID" --seeds 0-4 \
    --out results/2026-11_tier3_labels/parts
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
