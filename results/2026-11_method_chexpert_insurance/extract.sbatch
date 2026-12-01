#!/bin/bash
#SBATCH --job-name=R4_extract
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_r4/results/2026-11_method_chexpert_insurance/logs/extract_%j.out
set -u
W=/home/sebasmos/orcd/pool/code/quantum/_wt_r4/results/2026-11_method_chexpert_insurance
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate $ENV
# no `module load cuda`: the pip nvidia libs inside the env provide CUDA 12.4 for torch 2.6.0+cu124
NV=$(ls -d $ENV/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr '\n' ':')$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $W
python -u extract.py 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
echo "rc=${PIPESTATUS[0]} end=$(date)"
