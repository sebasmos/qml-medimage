#!/bin/bash
#SBATCH --job-name=S7_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S7/logs/%x_%j.out
# submit as: sbatch --partition=mit_preemptable --gres=gpu:l40s:1 s7_worker.sbatch ARMS   (typed GRES; only S7_ jobs; at most 2 GPUs at a time)
# resumable: finished tasks are skipped, a requeue or resubmit continues.
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 S7_THREADS=6
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S7
python -u s7_run.py worker "$@"
echo "rc=$? end=$(date)"
