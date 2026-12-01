#!/bin/bash
#SBATCH --job-name=J_medsig
#SBATCH --array=1-19%4
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19/logs/extract_s%a_%A_%a.out
# usage: sbatch extract.sbatch        (array index = seed; resumable: a task whose parquet exists exits at once)
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate $ENV
# no `module load cuda`: the pip nvidia libs inside the env provide CUDA 12.4 for torch 2.6.0+cu124
NV=$(ls -d $ENV/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr '\n' ':')$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
SEED=$SLURM_ARRAY_TASK_ID
echo "host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID seed=$SEED start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $W
python -u scripts/extract_medsiglip.py --seed $SEED --batch ${BATCH:-32} --limit ${LIMIT:-0} 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
echo "rc=${PIPESTATUS[0]} end=$(date)"
