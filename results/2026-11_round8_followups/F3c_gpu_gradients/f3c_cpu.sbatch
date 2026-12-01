#!/bin/bash
#SBATCH --job-name=F3_e5_cpu
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3c_gpu_gradients/logs/%x_%j.out
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH PYTHONDONTWRITEBYTECODE=1
PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
echo host=$(hostname) job=$SLURM_JOB_ID $(date)
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F3c_gpu_gradients
# fast solver:     sbatch --job-name=F3_e5_fast --time=06:00:00 --export=ALL,ARGS="fast" f3c_cpu.sbatch      (draws 0 and 1)
# original solver: sbatch --job-name=F3_e5_exact_d1c0 --export=ALL,ARGS="exact 1 0" f3c_cpu.sbatch           (chain of links, see f3c_submit.sh)
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
if [ "$ARGS" = "fast" ]; then for d in 0 1; do [ -f /orcd/pool/005/sebasmos/s5_scale/f3c/draw$d/classes.npz ] && $PY -u f3c_cpu.py fast $d; echo rc_d$d=$?; done
else $PY -u f3c_cpu.py $ARGS; echo rc=$?; fi
