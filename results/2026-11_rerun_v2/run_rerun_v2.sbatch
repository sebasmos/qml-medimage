#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=rerun_v2
#SBATCH --array=0-32
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_step4/results/2026-11_rerun_v2/logs/rerun_v2_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_step4
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD)"
MODELS=(medsiglip-v2 rad-dino vit-b32-timm); QS=(2 3 4 5 6 8 9 10 11 12 16)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 11))]}; Q=${QS[$((SLURM_ARRAY_TASK_ID % 11))]}
python -u results/2026-11_rerun_v2/run.py compute --model "$MODEL" --q "$Q" --seeds 0-9 --out results/2026-11_rerun_v2/parts --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
