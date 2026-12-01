#!/bin/bash
#SBATCH --job-name=elixr_vmrg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/vmerge_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/vmerge_%j.err
# Merge all 32 sharded Step 2 verification outputs into parts/verify_summary.json and parts/verify_by_source.csv.
# Submit from repository root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_elixr_coreset_repro/elixr_verify_merge.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
TF_ENV="$REPO/work/elixr_maps/tf_venv"
mkdir -p "$DIR/logs" "$DIR/parts"

export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=2

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$TF_ENV/bin/python" -B -u elixr_extract.py --mode verify-merge --num-shards 32
RC=$?
echo "exit=$RC done=$(date -Is)"
exit "$RC"
