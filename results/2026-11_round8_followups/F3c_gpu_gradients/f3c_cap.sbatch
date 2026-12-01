#!/bin/bash
#SBATCH --job-name=F3_e5_cap
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3c_gpu_gradients/logs/%x_%j.out
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3c_gpu_gradients
# submit: sbatch --partition=mit_preemptable --gres=gpu:a100:1 f3c_cap.sbatch      (draws 0 and 1, resumable per draw)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for d in 0 1; do $PY -u f3c_capture.py $d; echo rc_d$d=$?; done
