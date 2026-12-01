#!/bin/bash
#SBATCH --job-name=QS6B_selwork
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S6b_medsiglip/logs/%x_%j.out
# submit: sbatch --partition=mit_preemptable --gres=gpu:a100:1 s6b_selwork.sbatch   (resumable: the 40 selections, then the downstream worker)
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S6b_medsiglip
/home/sebasmos/orcd/pool/envs/qml-embed/bin/python -u s6b_select.py worker; echo sel_rc=$?
/home/sebasmos/orcd/pool/envs/qml-embed/bin/python -u s6b_run.py worker; echo rc=$?
