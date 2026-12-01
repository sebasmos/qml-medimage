#!/bin/bash
#SBATCH --job-name=vit_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_vit/logs/smoke_%j.err
# Step 2 smoke + 500-row ViT-B/32 equality check + subset k=0 q in {4,8} + full + pool_rebuild smoke.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_vit/vit_smoke.sbatch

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
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
"$ENV_EMB/bin/python" -B -u vit_extract.py --smoke --batch 64 || exit $?
"$ENV_EMB/bin/python" -B -u pool_rebuild.py --smoke || exit $?
echo "exit=0 done=$(date -Is)"
exit 0
