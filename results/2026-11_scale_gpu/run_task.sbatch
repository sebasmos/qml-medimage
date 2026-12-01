#!/bin/bash
#SBATCH --job-name=kgpu
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage/results/2026-11_scale_gpu/logs/task_%A_%a.log
# Experiment K-GPU, one (encoder, seed, q, beta) task per array element, one GPU each.
# Resumable: finished pair blocks are on disk and skipped on restart.
# Usage: sbatch --array=0-71%6 run_task.sbatch
set -u
cd /orcd/pool/005/sebasmos/code/QML-MedImage
# no cuda module: the env ships cuBLAS/cuSOLVER/cuTensorNet as pip wheels and the 12.9.1 module libcusolver clashes with them
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
python -c "from cuquantum import cutensornet as cutn; h=cutn.create(); print('cutn ok'); cutn.destroy(h)" || { echo "cutensornet load failed"; exit 3; }
trap 'echo "signal USR1 at $(date), requeueing"; scontrol requeue ${SLURM_JOB_ID}; exit 0' USR1
echo "job ${SLURM_JOB_ID} array ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname) partition ${SLURM_JOB_PARTITION} restart ${SLURM_RESTART_COUNT:-0} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u results/2026-11_scale_gpu/scale_gpu.py --task "${SLURM_ARRAY_TASK_ID}" --block 2500 &
PID=$!
wait $PID
RC=$?
echo "python exit ${RC} at $(date)"
exit $RC
