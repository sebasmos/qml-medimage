#!/bin/bash
#SBATCH --job-name=QFLQTO_conc
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/gap5d_to_logs/%x_%j.out
set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_large_q_train_only || exit 1
export PYTHONDONTWRITEBYTECODE=1
N="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS="$N" OPENBLAS_NUM_THREADS="$N" MKL_NUM_THREADS="$N"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u flqto_run.py --step conc-batch --n-jobs "$N"
