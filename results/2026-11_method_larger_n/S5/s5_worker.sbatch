#!/bin/bash
#SBATCH --job-name=S5_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S5/logs/%x_%j.out
# submit as: sbatch --partition=mit_preemptable --gres=gpu:h100:1 s5_worker.sbatch   (typed GRES; at most 4 preemptable + 2 normal GPUs)
# resumable: finished tasks are skipped, a requeue or resubmit continues.
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S5
python -u s5_run.py worker
echo "rc=$? end=$(date)"
