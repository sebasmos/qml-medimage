#!/bin/bash
#SBATCH --job-name=S6_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S6/logs/%x_%j.out
# submit: sbatch --partition=mit_preemptable --gres=gpu:a100:1 --export=ALL,ORDER=asc s6_sel.sbatch   (ORDER=asc|desc; resumable)
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo host=$(hostname) job=$SLURM_JOB_ID
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S6
python -u s6_run.py worker
echo rc=$?
