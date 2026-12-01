#!/bin/bash
#SBATCH --job-name=pp_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/agg_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/agg_%j.err
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_pool_provenance/pp_agg.sbatch

set -euo pipefail
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_pool_provenance"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
mkdir -p "$DIR/logs"

cd "$DIR"
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$PY" -B pp_aggregate.py
echo "done=$(date -Is)"
