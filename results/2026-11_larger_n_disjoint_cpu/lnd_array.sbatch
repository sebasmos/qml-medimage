#!/bin/bash
#SBATCH --job-name=QLND_cpu
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-29
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_larger_n_disjoint_cpu/logs/%x_%A_%a.log
# Production array (30 tasks, 210 CPU-only patient-disjoint units up to N=16,000).
# Resumable: completed units in parts/ are skipped on --requeue.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_larger_n_disjoint_cpu/lnd_array.sbatch
mkdir -p /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_larger_n_disjoint_cpu/logs
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_larger_n_disjoint_cpu/lnd_run.py --task "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
