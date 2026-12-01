#!/bin/bash
#SBATCH --job-name=r20_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=results/2026-11_repro_20_original/logs/r20_agg_%j.log

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
mkdir -p results/2026-11_repro_20_original/logs
export PYTHONPYCACHEPREFIX=/tmp/r20_pyc_agg_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -u results/2026-11_repro_20_original/r20_aggregate.py
rm -rf "/tmp/r20_pyc_agg_${SLURM_JOB_ID}"
