#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH -c 4 --mem=12G --time=02:00:00 --job-name=hk_r4smoke
#SBATCH --output=logs/r4smoke_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0; eval "$(conda shell.bash hook)"; conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for m in l55 l56_pls l56_lda l57 k09 t07 o08 w27 scores d20_first d20_last m22b x03; do
  Q=4; [ $m = x03 ] && Q=8
  echo "=== $m"; S=$(date +%s); python -u run_r4.py compute --mode $m --model rad-dino --q $Q --seeds 0-0 2>&1 | tail -4; echo "rc=$? $(($(date +%s)-S))s"
done
echo "=== p23"; S=$(date +%s); python -u run_r4.py compute --mode p23 --model rad-dino --q 128 --seeds 0-0 2>&1 | tail -5; echo "$(($(date +%s)-S))s"
