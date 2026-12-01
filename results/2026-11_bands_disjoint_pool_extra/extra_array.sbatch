#!/bin/bash
#SBATCH --job-name=QEX_extra
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-107
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_extra/logs/%x_%A_%a.log
# Production array: tasks 0-107 cover medsiglip-v2 (0-53) and rad-dino (54-107); tasks 108-161 cover vit-b32-timm once Tier 1a finishes.
# Resumable: completed units in parts/ are skipped on --requeue.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_extra/extra_array.sbatch
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" --array=108-161 results/2026-11_bands_disjoint_pool_extra/extra_array.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX="/tmp/qextra_pyc_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
cd "$CLONE" || exit 2
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_bands_disjoint_pool_extra/extra_run.py --task "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK" ${EXTRA_ARGS:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
