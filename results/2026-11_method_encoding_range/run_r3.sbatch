#!/bin/bash
#SBATCH --job-name=r3_enc
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801
#SBATCH --array=0-11
#SBATCH --output=logs/r3_%A_%a.out
# 12 tasks: 0-5 = {medsiglip-448-v2, rad-dino} x q in {4, 8, 11}; 6-8 = breast_cancer x q; 9-11 = synthetic_noisy x q. Seeds 0-9.
# Smoke: sbatch --array=0,6 --export=ALL,SEEDS=0,OUT=smoke run_r3.sbatch   (submit from this results folder)
module load miniforge/24.3.0-0
source activate qml-medimage 2>/dev/null || conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "${SLURM_SUBMIT_DIR}"
MODELS=(medsiglip-448-v2 rad-dino)
QS=(4 8 11)
SK=(breast_cancer synthetic_noisy)
i=${SLURM_ARRAY_TASK_ID}
Q=${QS[$((i % 3))]}
if [ "$i" -lt 6 ]; then
  python run.py compute --dataset mimic --model "${MODELS[$((i / 3))]}" --q "$Q" --seeds "${SEEDS:-0-9}" --out "${OUT:-parts}"
else
  python run.py compute --dataset "${SK[$(((i - 6) / 3))]}" --q "$Q" --seeds "${SEEDS:-0-9}" --out "${OUT:-parts}"
fi
