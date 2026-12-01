#!/bin/bash
#SBATCH --job-name=F2_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F2/logs/%x_%j.out
# submit as: sbatch --partition=mit_preemptable --gres=gpu:a100:1 f2_worker.sbatch   (typed GRES, FP64 capable; at most 2 GPUs; chained with --dependency=afterany)
# resumable: finished tasks are skipped, a requeue or resubmit continues.  Stops claiming after F2_BUDGET_MIN minutes.
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F2
python -u f2_run.py worker &
sleep 20
python -u f2_run.py worker &
wait
echo "rc=$? end=$(date)"
