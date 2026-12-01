#!/bin/bash
#SBATCH --job-name=r7b_sgpu
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=00:30:00
# usage: sbatch -p mit_preemptable,mit_normal_gpu --gres=gpu:<type>:1 --export=ALL,GPUTYPE=<type> run_r7b_sgpu.sbatch
# R7b: the authors' single-GPU, single-pair benchmark, script unchanged, hard timeout 1500 s
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
mkdir -p $D/logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
echo job $SLURM_JOB_ID host $(hostname) gputype ${GPUTYPE:-?}; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
cd ~/orcd/pool/code/quantum/cutn-qsvm/benchmark
timeout 1500 mpirun -np 1 python -u banchmark_qsvm_tnsm-mpi_sgpu.py
echo exit $?
