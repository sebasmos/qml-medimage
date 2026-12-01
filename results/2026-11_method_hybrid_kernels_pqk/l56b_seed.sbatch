#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_l56b_s
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/l56b_s_%j.log
# one seed of one cell (arguments: ARM MODEL Q SEED); same driver, resumable (a finished seed is skipped)
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u run_l56b.py compute --arm $1 --model $2 --q $3 --seeds $4-$4
