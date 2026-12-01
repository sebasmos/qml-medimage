#!/bin/bash
#SBATCH --job-name=O2_wide
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-59
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_widegrid_o2/logs/O2_wide_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_widegrid_o2/logs/O2_wide_%A_%a.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$REPO" || exit 2
mkdir -p results/2026-11_finite_shot_widegrid_o2/logs results/2026-11_finite_shot_widegrid_o2/parts work/o2_ckpt
echo "shard=$SLURM_ARRAY_TASK_ID node=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$PY" -B -u results/2026-11_finite_shot_widegrid_o2/o2_run.py --shard "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
echo "end=$(date)"
