#!/bin/bash
#SBATCH --job-name=n1_reopen
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801
#SBATCH --array=0-5
#SBATCH --output=logs/n1_%A_%a.out
# 6 tasks = {medsiglip-448-v2, rad-dino} x q in {4, 6, 8}; seeds 0-9 each.
# Smoke run: sbatch --array=0 --export=ALL,SEEDS=0,OUT=smoke run_n1.sbatch
module load miniforge/24.3.0-0
source activate qml-medimage 2>/dev/null || conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "${SLURM_SUBMIT_DIR}"   # submit from results/2026-11_method_reopen_dead_ends
MODELS=(medsiglip-448-v2 rad-dino)
QS=(4 6 8)
i=${SLURM_ARRAY_TASK_ID}
MODEL=${MODELS[$((i / 3))]}
Q=${QS[$((i % 3))]}
python run.py compute --model "$MODEL" --q "$Q" --seeds "${SEEDS:-0-9}" --out "${OUT:-parts}"
