#!/bin/bash
#SBATCH --job-name=QDP_vit_bands
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-29
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/%x_%A_%a.log
# Production array (30 tasks, 414 units total) for ViT-B/32 on 18 patient-disjoint subsets.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_vit/vit_bands_array.sbatch

set -u
CLONE="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
mkdir -p "$CLONE/results/2026-11_bands_disjoint_pool_vit/logs"
export PYTHONDONTWRITEBYTECODE=1

cd "$CLONE" || exit 2
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_bands_disjoint_pool_vit/vit_bands_run.py --task "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -Is)"
exit $RC
