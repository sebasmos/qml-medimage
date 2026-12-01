#!/bin/bash
#SBATCH --job-name=r7b_cpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:10:00
# R7b: the authors' CPU tensor-network baseline (opt_einsum), one data pair, script unchanged, hard timeout 3600 s
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
mkdir -p $D/logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo job $SLURM_JOB_ID host $(hostname) cpus $SLURM_CPUS_PER_TASK; lscpu | grep "Model name" | head -1
cd ~/orcd/pool/code/quantum/cutn-qsvm/benchmark
timeout 3600 python -u banchmark_qsvm_tnsm-opt_einsum.py
echo exit $?
