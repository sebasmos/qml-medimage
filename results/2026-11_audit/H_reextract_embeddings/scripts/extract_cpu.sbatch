#!/bin/bash
#SBATCH --job-name=H_reextract_cpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings/logs/extract_%x_%j.out
# CPU fallback while the per-user GPU quota is held by the audit arrays.
# usage: sbatch --export=ALL,SEED=0[,ENCODERS="vit32 rad-dino medsiglip"] extract_cpu.sbatch
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
ENCODERS=${ENCODERS:-"vit32 rad-dino medsiglip"}
echo "host=$(hostname) job=$SLURM_JOB_ID encoders=$ENCODERS seed=$SEED cpus=$SLURM_CPUS_PER_TASK start=$(date)"
cd $W
for ENC in $ENCODERS; do
  python scripts/extract_embeddings.py --encoder $ENC --seed $SEED --batch 16
  echo "encoder=$ENC rc=$? $(date)"
done
echo "end=$(date)"
