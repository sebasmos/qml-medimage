#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=hk_l56b_smoke
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/l56b_smoke_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SC=/home/sebasmos/orcd/pool/data_private/l56b_smoke
export L56B_SCORES=$SC/scores
for Q in 4 64; do
  /usr/bin/time -v python -u run_l56b.py compute --arm null --model rad-dino --q $Q --seeds 0 --out $SC/parts 2>&1 | egrep "seed=|Maximum resident|Elapsed|Error|Traceback|rror"
done
