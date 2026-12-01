#!/bin/bash
#SBATCH --job-name=N5_extract
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/logs/extract_%x_%A_%a.out
# usage: sbatch --array=0-9%1 --export=ALL,ENCODER=rad-dino extract.sbatch          (shards 0-9 of 2,000 images)
#        sbatch --export=ALL,ENCODER=medsiglip,VALIDATE=1 extract.sbatch             (200-image validation vs stored seed 0)
# Resumable: a shard whose parquet exists is skipped.  No `module load cuda`.
set -u
: "${ENCODER:?set ENCODER}"
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate $ENV
NV=$(ls -d $ENV/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
echo "host=$(hostname) job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-na} encoder=$ENCODER start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n
if [ "${VALIDATE:-0}" = "1" ]; then
  python -u extract_n5.py --encoder $ENCODER --validate 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
else
  python -u extract_n5.py --encoder $ENCODER --shard $SLURM_ARRAY_TASK_ID 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
fi
echo "rc=${PIPESTATUS[0]} end=$(date)"
