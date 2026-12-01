#!/bin/bash
#SBATCH --job-name=QDP_vit_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/%x_%j.log
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_vit/vit_agg.sbatch

set -u
CLONE="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
mkdir -p "$CLONE/results/2026-11_bands_disjoint_pool_vit/logs"
export PYTHONDONTWRITEBYTECODE=1

cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_bands_disjoint_pool_vit/vit_aggregate.py
RC=$?
echo "exit=$RC end=$(date -Is)"
exit $RC
