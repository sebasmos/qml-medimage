#!/bin/bash
#SBATCH --job-name=H_vit32timm
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings/logs/extract_%x_%j.out
# usage: sbatch --export=ALL,SEED=0 extract_timm.sbatch
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with access to the gated dataset}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $W
echo "host=$(hostname) job=$SLURM_JOB_ID seed=$SEED start=$(date)"
python -u scripts/extract_timm_vit32.py --seed $SEED --batch 32 2>&1 | grep -v "Warning\|warn"
echo "rc=$? end=$(date)"
