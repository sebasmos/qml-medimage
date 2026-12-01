#!/bin/bash
#SBATCH --job-name=vit_ext_cpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-9
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/extcpu_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/extcpu_%A_%a.err
# Pre-registered 10-shard CPU fallback if GPU queue waits > 15 min (assemble via vit_extract.py --assemble).
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_vit/vit_extract_cpu.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_bands_disjoint_pool_vit"
ENV_EMB="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs"

export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$ENV_EMB/bin/python" -B -u vit_extract.py --shard "$SLURM_ARRAY_TASK_ID" --n-shards 10 --batch 64
RC=$?
echo "exit=$RC done=$(date -Is)"
exit $RC
