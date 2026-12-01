#!/bin/bash
#SBATCH --job-name=QFV_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime/logs/%x_%j.out
# Aggregation only (no git): parts/*.csv -> per_seed.csv, cells.csv, map_level.csv, decision.json, summary.md
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fv_aggregate.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
