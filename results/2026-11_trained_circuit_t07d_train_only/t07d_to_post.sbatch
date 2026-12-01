#!/bin/bash
#SBATCH --job-name=QTD_agg
#SBATCH --partition=mit_quicktest,mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07d_to_private/logs/%x_%j.log
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07d_train_only
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
cd "$D"
echo "post job=$SLURM_JOB_ID host=$(hostname) start=$(date)"
$PY -u t07d_to_aggregate.py stageA stageB compare
$PY -u recompute_independent.py
echo "post end=$(date)"
