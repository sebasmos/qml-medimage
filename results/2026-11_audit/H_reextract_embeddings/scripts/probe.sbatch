#!/bin/bash
#SBATCH --job-name=H_probe
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings/logs/probe_%j.out
# Probe candidate checkpoints / poolings against the stored vectors on a 64-image subset (GPU).
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with access to the gated dataset}"
cd $W
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
for t in "medsiglip 0" "medsiglip 1" "medsiglip 5" "vit32-cls 0" "vit32-gap 0" "rad-dino 0" "rad-dino 1"; do
  set -- $t
  echo "=== target $1 seed $2"
  python -u scripts/probe_checkpoints.py --target $1 --seed $2 --n 64 2>&1 | grep -v "Warning\|warn\|UNEXPECTED\|MISSING\|^Key\|^---\|Notes\|ignored\|^$\|it/s\|%|\|LOAD REPORT\|newly initialized\|^text_model\|^logit"
done
echo "end=$(date)"
