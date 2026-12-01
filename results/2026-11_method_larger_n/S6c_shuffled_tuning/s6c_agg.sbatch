#!/bin/bash
#SBATCH --job-name=QE1_agg
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S6c_shuffled_tuning/logs/%x_%j.out
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_larger_n/S6c_shuffled_tuning
PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
# submit: sbatch --partition=mit_normal s6c_agg.sbatch   (CPU; aggregation and README)
$PY -u s6c_aggregate.py 1000 | tee logs/agg_last.txt
echo rc=${PIPESTATUS[0]}
