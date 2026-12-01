#!/bin/bash
#SBATCH --job-name=QE1_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S6c_shuffled_tuning/logs/%x_%j.out
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S6c_shuffled_tuning
PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
# submit: sbatch --partition=mit_preemptable --gres=gpu:a100:1 s6c_smoke.sbatch
export S6C_SMOKE=1
$PY -u s6c_shuffle.py && $PY -u s6c_run.py smoke
echo rc=$?
