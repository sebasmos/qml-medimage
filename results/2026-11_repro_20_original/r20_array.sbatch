#!/bin/bash
#SBATCH --job-name=r20_arr
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --array=0-72%36
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=results/2026-11_repro_20_original/logs/r20_arr_%A_%a.log

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
mkdir -p results/2026-11_repro_20_original/logs results/2026-11_repro_20_original/parts
export PYTHONPYCACHEPREFIX=/tmp/r20_pyc_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -u results/2026-11_repro_20_original/r20_run.py --task-id "${SLURM_ARRAY_TASK_ID}"
rm -rf "/tmp/r20_pyc_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
