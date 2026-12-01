#!/bin/bash
#SBATCH --job-name=S8_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_main/results/2026-11_method_interpretability/logs/%x_%j.out
# submit as: sbatch --partition=mit_preemptable --gres=gpu:h100:1 s8_worker.sbatch   (typed GRES, FP64 needed; at most 2 GPUs at a time)
# resumable: finished tasks are skipped, a requeue or resubmit continues.  Stops claiming after S8_BUDGET_MIN minutes.
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_main/results/2026-11_method_interpretability
# two worker processes share the GPU (claim files keep them apart): stage P is CPU bound, stage F is GPU bound
python -u s8_run.py worker &
sleep 20
python -u s8_run.py worker &
wait
echo "rc=$? end=$(date)"
