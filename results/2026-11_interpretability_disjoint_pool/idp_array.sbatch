#!/bin/bash
#SBATCH --job-name=QIDP_cpu
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-37
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_interpretability_disjoint_pool/logs/%x_%A_%a.log
# Production array (38 tasks, 232 CPU complex128 retuned interpretability units across 20 subsets + 18 groups).
# Resumable: completed units in parts/ are skipped on --requeue.
mkdir -p /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_interpretability_disjoint_pool/logs
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_interpretability_disjoint_pool/idp_run.py --task "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
