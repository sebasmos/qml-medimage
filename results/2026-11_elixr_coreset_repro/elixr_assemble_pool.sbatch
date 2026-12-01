#!/bin/bash
#SBATCH --job-name=elixr_asm
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/assemble_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/assemble_%j.err
# Conditional Step 3 Pool V assembly + seed_0 cross-check (ONLY IF Step 2 gate_status == VERIFIED).
# Submit from repository root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_elixr_coreset_repro/elixr_assemble_pool.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
TF_ENV="$REPO/work/elixr_maps/tf_venv"
mkdir -p "$DIR/logs" "$DIR/parts"

export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=2

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$TF_ENV/bin/python" -B -u elixr_extract.py --mode pool-assemble --num-shards 8
RC=$?
echo "exit=$RC done=$(date -Is)"
exit "$RC"
