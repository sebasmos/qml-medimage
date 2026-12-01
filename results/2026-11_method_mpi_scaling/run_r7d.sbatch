#!/bin/bash
#SBATCH --job-name=r7d
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --requeue
# R7d: state-vector and CPU baselines for one kernel entry (run_r7d.py). Resumable (results.jsonl lines are not repeated).
# usage: sbatch -p mit_preemptable,mit_normal_gpu --gres=gpu:a100:1 --job-name=r7d_a100 --export=ALL,TAG=a100,QS=2-33,42,52,62,82,102,128,192,256 run_r7d.sbatch
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
mkdir -p $D/logs $D/${OUTDIR:-out_r7d}
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo job $SLURM_JOB_ID host $(hostname) tag ${TAG:-a100}; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; lscpu | grep "Model name"
cd $D
python -u run_r7d.py --qs "${QS:-2-33}" --tag "${TAG:-a100}" --out "${OUTDIR:-out_r7d}"
echo exit $?
