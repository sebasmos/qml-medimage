#!/bin/bash
#SBATCH --job-name=r7unch
#SBATCH --partition=mit_normal_gpu
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --gres=gpu:l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=00:20:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling/logs/unchanged_%j.log
# Test A: authors script, unmodified, 1 rank. Hard timeout 600 s (it sweeps up to 784 qubits).
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
cd ~/orcd/pool/code/quantum/cutn-qsvm/benchmark
timeout 600 mpirun -np 1 python -u banchmark_qsvm_tnsm-mpi_mgpu.py
echo exit $?
