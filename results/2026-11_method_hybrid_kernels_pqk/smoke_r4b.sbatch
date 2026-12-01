#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH -c 4 --mem=16G --time=01:30:00 --job-name=hk_r4bsmoke
#SBATCH --output=logs/r4bsmoke_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0; eval "$(conda shell.bash hook)"; conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for spec in "l57b 4" "t07b 4" "t07b 12" "o08b 64"; do
  set -- $spec
  S=$(date +%s); echo "=== $1 q=$2"; python -u run_r4b.py compute --mode $1 --model rad-dino --q $2 --seeds 0-0 2>&1 | tail -3; echo "$(( $(date +%s) - S )) s"
done
