#!/bin/bash
#SBATCH --job-name=H_reextract
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings/logs/extract_%x_%j.out
# usage: sbatch --export=ALL,SEED=0[,ENCODERS="medsiglip rad-dino vit32"][,LIMIT=0] extract.sbatch
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
ENCODERS=${ENCODERS:-"medsiglip rad-dino vit32"}
echo "host=$(hostname) job=$SLURM_JOB_ID encoders=$ENCODERS seed=$SEED start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $W
for ENC in $ENCODERS; do
  python scripts/extract_embeddings.py --encoder $ENC --seed $SEED --batch ${BATCH:-32} --limit ${LIMIT:-0}
  echo "encoder=$ENC rc=$? $(date)"
done
echo "end=$(date)"
