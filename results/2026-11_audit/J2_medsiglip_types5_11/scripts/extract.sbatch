#!/bin/bash
#SBATCH --job-name=J2_medsig
#SBATCH --array=0-9%3
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/J2_medsiglip_types5_11/logs/extract_shard%a_%A_%a.out
# usage: sbatch extract.sbatch   (array index = shard of the unique-image list; resumable: a task whose npy exists exits at once)
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/J2_medsiglip_types5_11
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate $ENV
NV=$(ls -d $ENV/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr '\n' ':')$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID shard=$SLURM_ARRAY_TASK_ID start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $W
python -u scripts/extract_shard.py --shard $SLURM_ARRAY_TASK_ID --batch ${BATCH:-32} --limit ${LIMIT:-0} 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
echo "rc=${PIPESTATUS[0]} end=$(date)"
