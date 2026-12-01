#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=R4_run
#SBATCH --array=0-15
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_r4/results/2026-11_method_chexpert_insurance/logs/run_%A_%a.log
W=/home/sebasmos/orcd/pool/code/quantum/_wt_r4
cd $W
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD)"
MODELS=(medsiglip rad-dino xraysiglip vit-b32-timm); QS=(4 8 11 16)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 4))]}; Q=${QS[$((SLURM_ARRAY_TASK_ID % 4))]}
python -u results/2026-11_method_chexpert_insurance/run.py compute --model "$MODEL" --q "$Q" --seeds 0-9 --out results/2026-11_method_chexpert_insurance/parts --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
