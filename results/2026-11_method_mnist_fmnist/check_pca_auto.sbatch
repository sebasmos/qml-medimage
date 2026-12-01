#!/bin/bash
#SBATCH --job-name=r5b_pca
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist/logs/%x_%j.out
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist
python -u check_pca_auto.py
