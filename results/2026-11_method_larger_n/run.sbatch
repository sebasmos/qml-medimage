#!/bin/bash
#SBATCH --job-name=N5_run
#SBATCH --array=0-7%8
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/logs/run_%x_%A_%a.out
# one task per (label, encoder, q) = TASKS[index] in run.py; resumable (finished (N, draw) are skipped), so a requeue or resubmit continues.
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n
python -u run.py --index $SLURM_ARRAY_TASK_ID --workers 8
echo "rc=$? end=$(date)"
