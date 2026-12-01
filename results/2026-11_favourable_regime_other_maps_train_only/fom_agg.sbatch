#!/bin/bash
#SBATCH --job-name=QFOM_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_other_maps_train_only/logs/%x_%j.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_other_maps_train_only
echo "agg job=$SLURM_JOB_ID host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fom_aggregate.py
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
