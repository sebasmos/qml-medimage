#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_l56c_oor
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/l56c_oor_%j.log
# out-of-range share only (argument: ARM); resumable per seed
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for M in medsiglip-448-v2 rad-dino; do for Q in 4 8 12 64 128; do python -u run_l56c.py oor --arm $1 --model $M --q $Q --seeds 0-19 || exit 1; done; done
