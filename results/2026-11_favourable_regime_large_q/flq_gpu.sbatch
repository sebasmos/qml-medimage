#!/bin/bash
#SBATCH --job-name=QTN_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qtn_large_q/logs/%x_%A_%a.out
# One GPU task of results/2026-11_favourable_regime_large_q (RUNBOOK.md). The partition and the typed GPU are given on
# the sbatch command line (for example -p mit_normal_gpu --gres=gpu:h200:1); the command to run is in CMD.
#   CMD="flq_kernels.py --selftest" sbatch -p mit_normal_gpu --gres=gpu:h200:1 --export=ALL flq_gpu.sbatch
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_large_q || exit 1
ENVP=/home/sebasmos/.conda/envs/qml-medimage
NV=$ENVP/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$ENVP/lib/python3.11/site-packages/cuquantum/lib:$ENVP/lib:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/tmp/qtn_pyc_${SLURM_JOB_ID}     # nothing is written into the code folders
export CUPY_CACHE_DIR=/tmp/qtn_cupy_${SLURM_JOB_ID}
N=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
echo "job=$SLURM_JOB_ID task=${SLURM_ARRAY_TASK_ID:-0} host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tr '\n' ';') restart=${SLURM_RESTART_COUNT:-0} start=$(date)"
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
