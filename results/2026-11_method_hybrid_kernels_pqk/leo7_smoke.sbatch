#!/bin/bash
#SBATCH --job-name=leo7_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:14:00
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/leo7_smoke_%j.out
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
python -u run_leo7.py 3
python -u run_leo7.py 23
