#!/bin/bash
#SBATCH --job-name=QSEC_es
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node4200,node2104,node2417,node3902,node1404,node2601,node3409,node3509,node2626,node2603,node2608,node2609,node4106,node2009,node2610,node1702,node1705,node3004,node4407,node3501,node2303,node2805,node4103,node3508
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits/logs/%x_%j.out
# Echocardiography cells on new patient splits (RUNBOOK.md).  Environment, thread settings, constraint and excluded
# nodes are those of results/2026-11_round8_followups/F4/f4_job_v3d.sbatch plus the four nodes its runbook added later
# and the nodes on which a job of this run sat without starting on 20 Nov 2026 (node2009 and the ten after it).
# usage (from the clone root; ES_SPLIT is the seed of the held-out patient draw):
#   sbatch --export=ALL,ES_SPLIT=<seed> [GPU options] es_job.sbatch kernels
#   sbatch --export=ALL,ES_SPLIT=<seed> --array=0-7 es_job.sbatch fits
#   sbatch --export=ALL,ES_SPLIT=<seed> [GPU options] es_job.sbatch worker     (removes the tuning Gram matrices of the split when its parts are complete)
#   sbatch es_job.sbatch splitcheck <out.csv> | agg | recount | aggrec (both in one job) | integrity | finish (integrity, agg, recount) | smokecheck
# es_submit.sh holds the exact lines.
set -u
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 S9_THREADS=6 F4_PROCS=${F4_PROCS:-$((SLURM_CPUS_PER_TASK - 1))}
BASE=/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits
export TRITON_CACHE_DIR=$BASE/triton_cache; mkdir -p $TRITON_CACHE_DIR
STORE=$BASE/${ES_TAG:-split_${ES_SPLIT:-0}}
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_echo_new_splits || exit 2
echo "host=$(hostname) job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-none} split=${ES_SPLIT:-none} tag=${ES_TAG:-} only=${ES_ONLY:-} gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) start=$(date) procs=$F4_PROCS commit=$(git rev-parse --short HEAD) args=$*"
case "$1" in
  fits)
    $ENV/bin/python -u es_run.py fits "$SLURM_ARRAY_TASK_ID"; rc=$? ;;
  worker)
    $ENV/bin/python -u es_run.py worker; rc=$?
    if [ $rc -eq 0 ] && $ENV/bin/python -u es_run.py status; then
      case "$STORE" in
        /orcd/pool/005/sebasmos/qsec_runs/echo_new_splits/*)
          n=$(ls "$STORE"/kernels/*.npy 2>/dev/null | wc -l)
          rm -f "$STORE"/kernels/*.npy
          echo "parts complete and every tuning cell in the cache: $n tuning Gram matrices of $STORE removed (they are recomputable from the stored folds)" ;;
      esac
    fi ;;
  agg)
    OMP_NUM_THREADS=4 $ENV/bin/python -u es_aggregate.py && $ENV/bin/python -u es_readme.py "${NOTES:-}"; rc=$? ;;
  integrity)
    OMP_NUM_THREADS=4 $ENV/bin/python -u es_integrity.py; rc=$? ;;
  finish)
    # load check of every per-task file, then aggregation, README, and the independent recount, in one job
    OMP_NUM_THREADS=4 $ENV/bin/python -u es_integrity.py && OMP_NUM_THREADS=4 $ENV/bin/python -u es_aggregate.py && $ENV/bin/python -u es_readme.py "${NOTES:-}" && echo "--- independent recount" && OMP_NUM_THREADS=4 $ENV/bin/python -u es_recount.py; rc=$? ;;
  aggrec)
    OMP_NUM_THREADS=4 $ENV/bin/python -u es_aggregate.py && $ENV/bin/python -u es_readme.py "${NOTES:-}" && echo "--- independent recount" && OMP_NUM_THREADS=4 $ENV/bin/python -u es_recount.py; rc=$? ;;
  recount)
    OMP_NUM_THREADS=4 $ENV/bin/python -u es_recount.py; rc=$? ;;
  smokecheck)
    OMP_NUM_THREADS=4 $ENV/bin/python -u es_smoke_check.py; rc=$? ;;
  *)
    $ENV/bin/python -u es_run.py "$@"; rc=$? ;;
esac
echo "rc=$rc end=$(date)"
exit $rc
