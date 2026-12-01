#!/bin/bash
#SBATCH --job-name=r5b_nv
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:40:00
#SBATCH --requeue
# R5b part A: one rank of the authors' cuTensorNet kernel on MNIST features, one GPU per job (no job can hold six).
# usage: sbatch -p mit_preemptable,mit_normal_gpu --gres=gpu:<type>:1 --export=ALL,FEAT=nv_feat_q128.npz,Q=128,SIZE=6,RANK=3 run_nv.sbatch
set -u
D=/orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist
cd $D; mkdir -p out_nv logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
echo job $SLURM_JOB_ID host $(hostname) q=${Q} rank ${RANK} of ${SIZE}; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -u nv_rank.py --feat ${FEAT} --q ${Q} --size ${SIZE} --rank ${RANK} --tag nv --out out_nv
