#!/bin/bash
#SBATCH --job-name=QFB1_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_b1_train_only/logs/%x_%j.out
# Aggregation only (no git)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_b1_train_only || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fb1_aggregate.py
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
