#!/bin/bash
#SBATCH --job-name=rm1
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --exclude=node1700,node1801
#SBATCH --array=0-159%60
#SBATCH --output=/orcd/pool/005/sebasmos/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/%x_%A_%a.out
# RM1: rank-matched RBF against the QSVM on the corrected pipeline; index = (encoder * 4 + q index) * 20 + seed
module load miniforge/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /orcd/pool/005/sebasmos/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
python -u run_rm1.py $SLURM_ARRAY_TASK_ID
