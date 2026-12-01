#!/bin/bash
#SBATCH --job-name=QTN_cpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459,node1618,node4407,node2301,node2003,node2006,node1602,node1928,node1632,node2618,node2009,node2635,node1902,node1705,node3207,node2623,node2605,node2608,node2633
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/logs/%x_%A_%a.out
# One CPU task of results/2026-11_favourable_regime_large_q (RUNBOOK.md); the command to run is in CMD, for example
#   CMD="flq_run.py --step work --units units_prod.txt" sbatch --array=0-39 --export=ALL --job-name=QTN_work flq_cpu.sbatch
# Tasks are resumable: a finished unit or arm is skipped, an arm that was interrupted continues from its stored fits.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_large_q || exit 1
ENVP=/home/sebasmos/.conda/envs/qml-medimage
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/tmp/qtn_pyc_${SLURM_JOB_ID}     # nothing is written into the code folders
N=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
echo "job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-0} host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') cpus=$N restart=${SLURM_RESTART_COUNT:-0} start=$(date)"
# The command runs as a child that receives the TERM signal of a time limit or a preemption (it then releases what it holds).
run() { $ENVP/bin/python -u "$@" & PID=$!; wait $PID; local rc=$?; while kill -0 $PID 2>/dev/null; do wait $PID; rc=$?; done; return $rc; }
trap 'STOP=1; [ -n "${PID:-}" ] && kill -TERM $PID 2>/dev/null' TERM
# CMDFILE: one command per line, the array task takes its own line; LINES: several lines run one after the other in this task
if [ -n "${CMDFILE:-}" ] && [ -n "${LINES:-}" ]; then
  RC=0
  for i in $LINES; do [ -n "${STOP:-}" ] && break; CMD=$(sed -n "${i}p" "$CMDFILE"); echo "cmd: $CMD"; run $CMD || RC=1; done
else
  if [ -n "${CMDFILE:-}" ]; then CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CMDFILE"); fi
  echo "cmd: $CMD"
  run $CMD
  RC=$?
fi
echo "exit=$RC end=$(date)"
exit $RC
