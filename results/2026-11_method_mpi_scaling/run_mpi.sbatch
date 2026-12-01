#!/bin/bash
#SBATCH --job-name=r7mpi
#SBATCH --partition=mit_normal_gpu
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=02:00:00
# usage: sbatch --gres=gpu:N --ntasks=N [--export=ALL,N_PTS=..,Q=..,TAG=..] run_mpi.sbatch
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
cd $D; mkdir -p out logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
echo job $SLURM_JOB_ID host $(hostname) ntasks $SLURM_NTASKS; nvidia-smi --query-gpu=index,name --format=csv,noheader
mpirun -np $SLURM_NTASKS python -u bench_mpi.py --n ${N_PTS:-100} --q ${Q:-64} --tag ${TAG:-t}_q${Q:-64}_n${N_PTS:-100}_g$SLURM_NTASKS --out out
