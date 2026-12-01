#!/bin/bash
#SBATCH --job-name=F4_v3b
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node2104,node2417,node3902
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4/logs/%x_%j.out
# RUNBOOK_F4.md Amendment 3b.  Submit lines: f4_submit_v3b.sh.  GPU stages add --gres=gpu:a100:1 on the sbatch line; fit stages are CPU-only arrays.
# usage: f4_job_v3b.sbatch <command of f4_run_v3b.py or agg> [stage]     (in an array job the task number is appended to "fits <stage>")
set -u
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 S9_THREADS=6 F4_PROCS=${F4_PROCS:-$((SLURM_CPUS_PER_TASK - 1))}
export TRITON_CACHE_DIR=/orcd/pool/005/sebasmos/f4_scale/triton_cache; mkdir -p $TRITON_CACHE_DIR
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4
echo "host=$(hostname) job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-none} start=$(date) procs=$F4_PROCS args=$*"
if [ "$1" = "agg" ]; then
  n=$(ls parts 2>/dev/null | wc -l); echo "parts=$n"
  if [ "$n" -lt 80 ]; then echo "only $n of 80 tasks done, not aggregating"; exit 0; fi
  OMP_NUM_THREADS=4 $ENV/bin/python -u f4_aggregate_v3.py
elif [ "$1" = "fits" ]; then
  $ENV/bin/python -u f4_run_v3b.py fits "$2" "$SLURM_ARRAY_TASK_ID"
else
  $ENV/bin/python -u f4_run_v3b.py "$@"
fi
echo "rc=$? end=$(date)"
