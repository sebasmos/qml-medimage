#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_s20
#SBATCH --array=0-59%30
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hks20_%A_%a.log
# Follow-up A, stage 1, seeds 10 to 19: one (cell, seed) per task. task = 6 * (seed - 10) + cell.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
MODELS=(medsiglip-448-v2 rad-dino); QS=(4 8 12)
CELL=$((SLURM_ARRAY_TASK_ID % 6)); SEED=$((10 + SLURM_ARRAY_TASK_ID / 6))
MODEL=${MODELS[$((CELL / 3))]}; Q=${QS[$((CELL % 3))]}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seed=$SEED"
python -u results/2026-11_method_hybrid_kernels_pqk/run.py compute --model "$MODEL" --q "$Q" --seeds $SEED --out results/2026-11_method_hybrid_kernels_pqk/parts
echo "exit=$? end=$(date)"
