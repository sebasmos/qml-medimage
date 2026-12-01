#!/bin/bash
#SBATCH --job-name=elixr_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/agg_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/agg_%j.err
# Submit from repository root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_elixr_coreset_repro/elixr_agg.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
PT_ENV="/orcd/pool/005/sebasmos/envs/qml-embed"
SEL_DIR="$REPO/work/elixr_maps/selections"
mkdir -p "$DIR/logs" "$DIR/parts"

export PYTHONDONTWRITEBYTECODE=1

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"

# Compute pairwise seed-to-seed summaries if Step 3 selections exist and verification passed
for ARM_NAME in fixed_split_42 per_seed_split; do
  CNT=$(ls "$SEL_DIR/${ARM_NAME}_"*.npy 2>/dev/null | wc -l)
  if [ "$CNT" -eq 40 ]; then
    echo "running pairwise stats for arm=$ARM_NAME"
    "$PT_ENV/bin/python" -B -u elixr_deepcore.py --pairwise --arm "$ARM_NAME" || exit $?
  fi
done

"$PT_ENV/bin/python" -B -u elixr_aggregate.py
RC=$?
echo "exit=$RC done=$(date -Is)"
exit "$RC"
