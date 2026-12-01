#!/bin/bash
#SBATCH --job-name=QE7_job
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node2603,node2608,node2609,node4106,node4207
#SBATCH --requeue
# RUNBOOK_F4b.md.  Submit lines: f4b_submit.sh (job name, resources and log file are set there).
# usage: f4b_job.sbatch fits p1|p2 | fitloop p1|p2 K N | workers | agg | <command of f4b_run.py> [arguments]
set -u
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 S9_THREADS=6 F4_PROCS=${F4_PROCS:-$((SLURM_CPUS_PER_TASK - 1))}
export TRITON_CACHE_DIR=/orcd/pool/005/sebasmos/f4b_scale/triton_cache; mkdir -p $TRITON_CACHE_DIR
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4b_partition_bandwidth
echo "host=$(hostname) job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-none} start=$(date) procs=$F4_PROCS args=$*"
if [ "$1" = "fits" ]; then
  $ENV/bin/python -u f4b_run.py fits "$2" "$SLURM_ARRAY_TASK_ID"; rc=$?
elif [ "$1" = "fitloop" ]; then
  # tasks I of 0..79 with I mod N = K, one after the other (resumable per fit); usage: fitloop p1|p2 K N
  rc=0
  for i in $(seq 0 79); do
    if [ $((i % $4)) -eq "$3" ]; then $ENV/bin/python -u f4b_run.py fits "$2" "$i" || rc=1; fi
  done
elif [ "$1" = "workers" ]; then
  # the four variants side by side on the one GPU of the job (separate claims, parts and scores per variant)
  rc=0; pids=""
  for v in p1g0 p2g0 p1g1 p2g1; do
    F4_PROCS=6 $ENV/bin/python -u f4b_run.py worker $v > logs/worker_${v}_${SLURM_JOB_ID}.out 2>&1 & pids="$pids $!"
  done
  for p in $pids; do wait $p || rc=1; done
  tail -n 3 logs/worker_*_${SLURM_JOB_ID}.out
  $ENV/bin/python -u f4b_run.py status || rc=1
elif [ "$1" = "agg" ]; then
  OMP_NUM_THREADS=4 $ENV/bin/python -u f4b_aggregate.py; rc=$?
  [ $rc -eq 0 ] && { $ENV/bin/python -u f4b_readme.py > /dev/null; rc=$?; }
else
  $ENV/bin/python -u f4b_run.py "$@"; rc=$?
fi
echo "rc=$rc end=$(date)"
exit $rc
