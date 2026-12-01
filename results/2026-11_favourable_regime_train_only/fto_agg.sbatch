#!/bin/bash
#SBATCH --job-name=QFTO_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_train_only/logs/%x_%j.out
# Aggregation only (no git): parts/*.csv -> per_seed.csv, contrasts.csv, variant_comparison.csv, by_q.csv, units.csv, decision.json, README.md
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_train_only || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fto_aggregate.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
