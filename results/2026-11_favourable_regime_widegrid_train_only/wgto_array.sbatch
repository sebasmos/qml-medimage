#!/bin/bash
#SBATCH --job-name=QWGTO_run
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-39
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid_train_only/logs/%x_%A_%a.out
# 40 tasks: 4 maps x 10 two-seed pairs (20 units per task, 800 units total).
# Submit with bad nodes excluded (strip newlines from exclude_nodes.txt):
#   EXCL=$(tr -d ' \r\n' < ../../work/qrp_candidates/exclude_nodes.txt | tr ',' '\n' | awk 'NF && !seen[$0]++' | paste -sd,)
#   sbatch --exclude="$EXCL" wgto_array.sbatch
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid_train_only
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u wgto_run.py --index "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
