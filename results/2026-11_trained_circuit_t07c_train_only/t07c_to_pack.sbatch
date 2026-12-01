#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07c_to_private/logs/%x_%j.log
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07c_train_only
export PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export LOGD=$REPO/work/t07c_to_private/logs
mkdir -p "$LOGD"
cd "$D"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
export STAGE TASKFILE
run_line() {
  N=$1
  read MODEL Q SEED GAIN < <(sed -n "${N}p" "$TASKFILE")
  LOG=$LOGD/${SLURM_JOB_NAME}_${TASKFILE%.tsv}_line${N}.log
  echo "job=$SLURM_JOB_ID line=$N host=$(hostname) start=$(date) $STAGE $MODEL q=$Q seed=$SEED gain=${GAIN:-}" >> "$LOG"
  if [ "$STAGE" = stage1 ]; then
    $PY -u t07c_to_run.py stage1 --model "$MODEL" --q "$Q" --seed "$SEED" --gain "$GAIN" >> "$LOG" 2>&1
  else
    $PY -u t07c_to_run.py stage2 --model "$MODEL" --q "$Q" --seed "$SEED" >> "$LOG" 2>&1
  fi
  RC=$?
  echo "end=$(date) rc=$RC" >> "$LOG"
  echo "line=$N rc=$RC $(date +%T)"
  return $RC
}
export -f run_line
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) $STAGE $TASKFILE lines $FIRST to $LAST npar=${NPAR:-4}"
seq "$FIRST" "$LAST" | xargs -P "${NPAR:-4}" -I{} bash -c 'run_line {}'
RC=$?
echo "end=$(date) rc=$RC"
exit $RC
