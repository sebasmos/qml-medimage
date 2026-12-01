#!/bin/bash
#SBATCH --job-name=QDP_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool/logs/%x_%j.log
# Aggregate production part files in parts/ (never smoke/) into summary tables and decision.json.
# No git commands in this job.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_bands_disjoint_pool/dp_aggregate.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
