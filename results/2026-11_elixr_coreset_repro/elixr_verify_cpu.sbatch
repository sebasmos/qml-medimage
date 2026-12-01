#!/bin/bash
#SBATCH --job-name=elixr_vcpu
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-31
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/vcpu_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/vcpu_%A_%a.err
# Sharded CPU fallback for Step 2 verification of all 4,597 unique seed_0 overlapping rows (32 shards x ~144 images).
# Submit from repository root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_elixr_coreset_repro/elixr_verify_cpu.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
TF_ENV="$REPO/work/elixr_maps/tf_venv"
mkdir -p "$DIR/logs" "$DIR/parts"

export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=2
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=16

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$TF_ENV/bin/python" -B -u elixr_extract.py --mode verify-shard --shard-id "$SLURM_ARRAY_TASK_ID" --num-shards 32 --workers 4
RC=$?
echo "exit=$RC done=$(date -Is)"
exit "$RC"
