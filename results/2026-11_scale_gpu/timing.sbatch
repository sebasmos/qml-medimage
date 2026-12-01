#!/bin/bash
#SBATCH --job-name=kgpu_timing
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --time=02:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage/results/2026-11_scale_gpu/logs/timing_%j.log
# Budget run for experiment K-GPU: 2,000 pairs at q = 64, 256 and full on one GPU.
# Usage: sbatch --partition=mit_normal_gpu --gres=gpu:h200:1 timing.sbatch medsiglip-448
#        sbatch --partition=mit_preemptable --gres=gpu:h100:1 timing.sbatch rad-dino
set -u
cd /orcd/pool/005/sebasmos/code/QML-MedImage
# no cuda module: the env ships cuBLAS/cuSOLVER/cuTensorNet as pip wheels and the 12.9.1 module libcusolver clashes with them
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$CONDA_PREFIX/lib/python3.11/site-packages/cuquantum/lib:${LD_LIBRARY_PATH:-}
python -c "from cuquantum import cutensornet as cutn; h=cutn.create(); print('cutn ok'); cutn.destroy(h)" || { echo "cutensornet load failed"; exit 3; }
MODEL="${1:-medsiglip-448}"
QS="${2:-64,256,full}"
echo "job $SLURM_JOB_ID on $(hostname) partition $SLURM_JOB_PARTITION model $MODEL qs $QS"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u results/2026-11_scale_gpu/scale_gpu.py --timing --model "$MODEL" --q "$QS" --n_pairs 2000
echo "exit $? at $(date)"
