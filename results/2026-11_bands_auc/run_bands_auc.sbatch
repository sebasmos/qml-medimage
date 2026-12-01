#!/bin/bash
# Bands by AUC next to F1 from the stored per-row predictions (no fit, no git here). Submit from the clone root:
#   sbatch results/2026-11_bands_auc/run_bands_auc.sbatch
#SBATCH --job-name=QAU_bands
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_auc/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "start=$(date) host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//')"
$PY -u results/2026-11_bands_auc/bands_auc.py; RC=$?
echo "exit=$RC end=$(date)"
exit $RC
