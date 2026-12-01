#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=hk_l56c_smoke
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/l56c_smoke_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SC=/home/sebasmos/orcd/scratch/l56c_smoke; mkdir -p $SC
export L56C_SCORES=$SC/scores
for A in rand pca; do python -u run_l56c.py compute --arm $A --model rad-dino --q 4 --seeds 0-0 --out $SC/$A; done
for A in rand pca pls; do python -u run_l56c.py oor --arm $A --model rad-dino --q 64 --seeds 0-0 --out $SC/oor; done
cat $SC/oor/*.csv
