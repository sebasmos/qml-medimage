#!/bin/bash
#SBATCH --job-name=F4_v3d
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node2104,node2417,node3902,node1404,node2601,node3409,node3509,node2626
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4/logs/%x_%j.out
# RUNBOOK_F4.md Amendment 3d: f4_job_v3c.sbatch with node4200 excluded and the foldpin and smoke commands added.  Submit lines: f4_submit_v3d.sh.
# usage: f4_job_v3d.sbatch foldpin | smoke | agg | fits <stage> | <command of f4_run_v3c.py> [stage]
set -u
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 S9_THREADS=6 F4_PROCS=${F4_PROCS:-$((SLURM_CPUS_PER_TASK - 1))}
export TRITON_CACHE_DIR=/orcd/pool/005/sebasmos/f4_scale/triton_cache; mkdir -p $TRITON_CACHE_DIR
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4
echo "host=$(hostname) job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-none} start=$(date) procs=$F4_PROCS args=$*"
if [ "$1" = "agg" ]; then
  n=$(ls parts 2>/dev/null | wc -l); echo "parts=$n"
  if [ "$n" -lt 80 ]; then echo "only $n of 80 tasks done, not aggregating"; exit 4; fi
  OMP_NUM_THREADS=4 $ENV/bin/python -u f4_aggregate_v3.py; rc=$?
elif [ "$1" = "foldpin" ]; then
  $ENV/bin/python -u f4_foldpin.py; rc=$?
elif [ "$1" = "smoke" ]; then
  $ENV/bin/python -u f4_smoke.py; rc=$?
elif [ "$1" = "fits" ]; then
  $ENV/bin/python -u f4_run_v3c.py fits "$2" "$SLURM_ARRAY_TASK_ID"; rc=$?
else
  $ENV/bin/python -u f4_run_v3c.py "$@"; rc=$?
fi
echo "rc=$rc end=$(date)"
exit $rc
