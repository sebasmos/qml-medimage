#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --constraint=rocky8
#SBATCH --job-name=hk_gpu_big
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/gpu_big_%j.log
# Blind spot B21: GPU against CPU matrix-product-state kernels on synthetic angles at 16, 64, 128 and 256 qubits (the first run covered 16 and 64) and three angle scales; no patient data.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")${LD_LIBRARY_PATH:-}
echo "host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
python -u test_gpu_vs_cpu.py 2>&1 | tail -80
echo "end=$(date)"
