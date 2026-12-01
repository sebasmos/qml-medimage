#!/bin/bash
#SBATCH --job-name=pp_prov
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/run_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_provenance/logs/run_%A_%a.err
# Production 500-image provenance check (task 0 = medsiglip-v2, task 1 = rad-dino).
# Submit from clone root (excluding bad nodes and Blackwell b200 nodes):
#   B200="node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1"
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt),$B200" results/2026-11_pool_provenance/pp_run.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_pool_provenance"
ENV="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs"

NV=$(ls -d "$ENV"/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d "$NV"/*/lib | tr "\n" ":")"$ENV/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

ENCS=("medsiglip-v2" "rad-dino")
ENC="${ENCS[$SLURM_ARRAY_TASK_ID]}"

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID enc=$ENC host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$ENV/bin/python" -B -u pp_run.py --encoder "$ENC" --batch 32 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^Notes:\|can be ignored\|LOAD REPORT"
RC=${PIPESTATUS[0]}
echo "exit=$RC done=$(date -Is)"
exit $RC
