#!/bin/bash
#SBATCH --job-name=vit_extract
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/extract_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/extract_%j.err
# Full 42,837-row ViT-B/32 CLS extraction -> untracked work/s5_scale/pool_vit-patch32-cls.npz.
# Submit from clone root:
#   B200="node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1"
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt),$B200" results/2026-11_bands_disjoint_pool_vit/vit_extract.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_bands_disjoint_pool_vit"
ENV_EMB="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs"

NV=$(ls -d "$ENV_EMB"/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d "$NV"/*/lib | tr "\n" ":")"$ENV_EMB/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$ENV_EMB/bin/python" -B -u vit_extract.py --full --batch 128
RC=$?
echo "exit=$RC done=$(date -Is)"
exit $RC
