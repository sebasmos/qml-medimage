#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH -c 4 --mem=12G --time=01:00:00 --job-name=hk_r4smoke2
#SBATCH --output=logs/r4smoke2_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
echo host=$(hostname)
module load miniforge/24.3.0-0; eval "$(conda shell.bash hook)"; conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -u run_r4.py compute --mode k09 --model rad-dino --q 4 --seeds 0-0 2>&1 | tail -3
python -u run_r4.py compute --mode t07 --model rad-dino --q 4 --seeds 0-0 2>&1 | tail -3
python - <<PY
import sys,time,numpy as np; sys.path.insert(0,".")
import run_r4 as R
Ftr,Fte,ytr,yte,folds=R.prep("rad-dino",0,64)
g,b=R.sim_tools(64)
t=time.time(); K=g(Ftr[:400]); print("gram 400x400 q=64", time.time()-t, flush=True)
t=time.time(); K=g(Ftr[:900]); print("gram 900x900 q=64", time.time()-t, flush=True)
t=time.time(); b(Ftr[:900]); print("bloch 900", time.time()-t, flush=True)
PY
