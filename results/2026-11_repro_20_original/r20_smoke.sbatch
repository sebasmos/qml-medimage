#!/bin/bash
#SBATCH --job-name=r20_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=results/2026-11_repro_20_original/logs/r20_smoke_%j.log

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
mkdir -p results/2026-11_repro_20_original/logs results/2026-11_repro_20_original/smoke
export PYTHONPYCACHEPREFIX=/tmp/r20_pyc_${SLURM_JOB_ID}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -u results/2026-11_repro_20_original/r20_run.py --smoke
rm -rf "/tmp/r20_pyc_${SLURM_JOB_ID}"
