#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07d_to_private/logs/%x_%j.log
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07d_train_only
export PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export LOGD=$REPO/work/t07d_to_private/logs
mkdir -p "$LOGD"
cd "$D"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
run_line() {
  N=$1
  read MODEL SEED < <(sed -n "${N}p" tasks_fid64_init.tsv)
  LOG=$LOGD/${SLURM_JOB_NAME}_line${N}.log
  echo "job=$SLURM_JOB_ID line=$N host=$(hostname) start=$(date) init_fid64 $MODEL seed=$SEED" >> "$LOG"
  $PY -u t07d_to_run.py init_fid64 --model "$MODEL" --seed "$SEED" >> "$LOG" 2>&1
  RC=$?
  echo "end=$(date) rc=$RC" >> "$LOG"
  echo "line=$N rc=$RC $(date +%T)"
  return $RC
}
export -f run_line
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) init_fid64 lines $FIRST to $LAST"
seq "$FIRST" "$LAST" | xargs -P 4 -I{} bash -c 'run_line {}'
RC=$?
echo "end=$(date) rc=$RC"
exit $RC
