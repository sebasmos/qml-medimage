#!/bin/bash
#SBATCH --job-name=pp_prov_cpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/runcpu_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/runcpu_%A_%a.err
# Pre-registered CPU fallback for 500-image provenance check if GPU queue wait > 10 min.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_pool_provenance/pp_run_cpu.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_pool_provenance"
ENV="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs"

export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

ENCS=("medsiglip-v2" "rad-dino")
ENC="${ENCS[$SLURM_ARRAY_TASK_ID]}"

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID enc=$ENC host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$ENV/bin/python" -B -u pp_run.py --encoder "$ENC" --batch 32 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^Notes:\|can be ignored\|LOAD REPORT"
RC=${PIPESTATUS[0]}
echo "exit=$RC done=$(date -Is)"
exit $RC
