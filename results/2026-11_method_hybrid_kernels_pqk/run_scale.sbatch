#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --job-name=hk_scale
#SBATCH --array=0-11
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hks_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD)"
MODELS=(medsiglip-448-v2 rad-dino); QS=(64 128 256); HALF=(0-4 5-9)
CELL=$((SLURM_ARRAY_TASK_ID % 6)); H=$((SLURM_ARRAY_TASK_ID / 6))
MODEL=${MODELS[$((CELL / 3))]}; Q=${QS[$((CELL % 3))]}; SEEDS=${SEEDS_OVERRIDE:-${HALF[$H]}}
python -u results/2026-11_method_hybrid_kernels_pqk/run_scale.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --out ${OUTDIR:-results/2026-11_method_hybrid_kernels_pqk/parts_scale}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
