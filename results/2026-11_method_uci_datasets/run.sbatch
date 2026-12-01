#!/bin/bash
#SBATCH --job-name=r2_uci
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801
#SBATCH --array=0-9
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_r2/results/2026-11_method_uci_datasets/logs/%x_%A_%a.out
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /orcd/pool/005/sebasmos/code/quantum/_wt_r2/results/2026-11_method_uci_datasets
python -u run.py ${DS:-${SLURM_ARRAY_TASK_ID}}
