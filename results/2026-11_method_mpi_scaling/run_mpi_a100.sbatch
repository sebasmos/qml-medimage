#!/bin/bash
#SBATCH --job-name=r7c
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH --requeue
# R7c: their MPI scheme on A100. usage: sbatch -p mit_preemptable,mit_normal_gpu --gres=gpu:h200:N --ntasks=N --export=ALL,N_PTS=400,Q=64 run_mpi_h200.sbatch
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
cd $D; mkdir -p ${OUTD:-out_a100} logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
echo job $SLURM_JOB_ID host $(hostname) ntasks $SLURM_NTASKS; nvidia-smi --query-gpu=index,name --format=csv,noheader
mpirun -np $SLURM_NTASKS python -u bench_mpi.py --n ${N_PTS} --q ${Q} --tag ${TAGP:-a100}_q${Q}_n${N_PTS}_g$SLURM_NTASKS --out ${OUTD:-out_a100} --scale ${SCALE:-1.0}
