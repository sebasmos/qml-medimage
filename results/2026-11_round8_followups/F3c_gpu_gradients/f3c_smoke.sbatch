#!/bin/bash
#SBATCH --job-name=F3_e5_smoke
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3c_gpu_gradients/logs/%x_%j.out
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3c_gpu_gradients
# submit: sbatch --partition=mit_preemptable --gres=gpu:a100:1 f3c_smoke.sbatch    (N = 400, private smoke folder, no file of this folder written)
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 F3C_SMOKE=1 F3C_N=400
rm -rf /orcd/pool/005/sebasmos/s5_scale/f3c_smoke
$PY -u f3c_capture.py 1 && $PY -u f3c_cpu.py fast 1 && $PY -u f3c_cpu.py exact 1 0 && $PY -u f3c_cpu.py exact 1 1 && $PY -u f3c_aggregate.py && $PY -u f3c_finalize.py; echo rc=$?
