#!/bin/bash
#SBATCH --job-name=QDP_vit_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/%x_%j.log
# Straggler helper for individual tasks on mit_quicktest (respect <= 8 jobs, <= 48 CPUs).
# Submit from clone root:
#   sbatch --export=ALL,TASK_ID=<0..29> --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_vit/vit_bands_unit.sbatch

set -u
: "${TASK_ID:?set TASK_ID}"
CLONE="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
mkdir -p "$CLONE/results/2026-11_bands_disjoint_pool_vit/logs"
export PYTHONDONTWRITEBYTECODE=1

cd "$CLONE" || exit 2
echo "task=$TASK_ID job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_bands_disjoint_pool_vit/vit_bands_run.py --task "$TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -Is)"
exit $RC
