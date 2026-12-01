#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=r1_bestcl
#SBATCH --array=0-7
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_r1/results/2026-11_method_best_classical/logs/r1_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_r1
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD)"
MODELS=(medsiglip-448-v2 rad-dino); FS=(4 8 16 full)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 4))]}; F=${FS[$((SLURM_ARRAY_TASK_ID % 4))]}
python -u results/2026-11_method_best_classical/run.py compute --model "$MODEL" --fs "$F" --seeds ${SEEDS:-0-9} --out ${OUTDIR:-results/2026-11_method_best_classical/parts} --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
