#!/bin/bash
#SBATCH --job-name=r5b_big
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=node1700,node1801
#SBATCH --array=0-79%40
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist/logs/%x_%A_%a.out
# array index = task*10 + seed  (tasks 0-7 as TASKS in run.py, seeds 0-9)
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /orcd/pool/005/sebasmos/code/quantum/_wt_r5/results/2026-11_method_mnist_fmnist
python -u run_big.py $((SLURM_ARRAY_TASK_ID / 10)) $((SLURM_ARRAY_TASK_ID % 10))
