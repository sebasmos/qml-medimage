#!/bin/bash
#SBATCH --job-name=QFS_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot/logs/%x_%j.log
# Aggregation of the finite-shot parts into CSV tables and summary.md. No git in this job.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date)"
"$PY" -u results/2026-11_finite_shot/fs_aggregate.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
