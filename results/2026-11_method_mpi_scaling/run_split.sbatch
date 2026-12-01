#!/bin/bash
#SBATCH --job-name=r7split
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling/logs/split_%j.log
# One rank of an S-way split of the pair list (bench_split.py), as its own single-GPU job: no single job can hold 6 GPUs (limits: 4 in mit_preemptable, 2 in mit_normal_gpu).
# usage: sbatch -p mit_preemptable,mit_normal_gpu --gres=gpu:l40s:1 --export=ALL,N_PTS=400,Q=64,SIZE=6,RANK=3,TAG=split6 run_split.sbatch
set -u
D=$HOME/orcd/pool/code/quantum/_wt_r7/results/2026-11_method_mpi_scaling
cd $D; mkdir -p out_split logs
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
echo job $SLURM_JOB_ID host $(hostname) q=${Q} n=${N_PTS} rank ${RANK} of ${SIZE}; nvidia-smi --query-gpu=index,name --format=csv,noheader
python -u bench_split.py --n ${N_PTS} --q ${Q} --size ${SIZE} --rank ${RANK} --tag ${TAG} --out out_split
