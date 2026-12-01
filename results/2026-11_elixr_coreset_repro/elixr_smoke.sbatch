#!/bin/bash
#SBATCH --job-name=elixr_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/smoke_%j.err
# Submit from repository root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_elixr_coreset_repro/elixr_smoke.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
TF_ENV="$REPO/work/elixr_maps/tf_venv"
PT_ENV="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs" "$DIR/smoke"

export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=4

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"

"$TF_ENV/bin/python" -B -u elixr_extract.py --mode smoke --n-smoke 16
RC1=$?
echo "smoke_extract_rc=$RC1"
if [ "$RC1" -ne 0 ]; then
  exit "$RC1"
fi

"$PT_ENV/bin/python" -B -u elixr_deepcore.py --smoke
RC2=$?
echo "smoke_deepcore_rc=$RC2 done=$(date -Is)"
exit "$RC2"
