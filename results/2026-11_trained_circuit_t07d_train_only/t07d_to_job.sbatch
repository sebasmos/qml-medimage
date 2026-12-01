#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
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
T=${THREADS:-4}
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export STAGE TASKFILE PAR=${PAR:-0} SPLIT=${SPLIT:-0}
run_line() {
  N=$1
  read MODEL Q SEED < <(sed -n "${N}p" "$TASKFILE")
  LOG=$LOGD/${SLURM_JOB_NAME}_${TASKFILE%.tsv}_line${N}.log
  echo "job=$SLURM_JOB_ID line=$N host=$(hostname) start=$(date) stage$STAGE $MODEL q=$Q seed=$SEED par=$PAR split=$SPLIT" >> "$LOG"
  if [ "$STAGE" = A ]; then
    $PY -u t07d_to_run.py stageA --model "$MODEL" --q "$Q" --seed "$SEED" --par "$PAR" >> "$LOG" 2>&1; RC=$?
  elif [ "$SPLIT" = 1 ]; then
    $PY -u t07d_to_run.py stageB --model "$MODEL" --q "$Q" --seed "$SEED" --kernel pqk >> "${LOG%.log}_pqk.log" 2>&1 &
    P1=$!
    $PY -u t07d_to_run.py stageB --model "$MODEL" --q "$Q" --seed "$SEED" --kernel fid --par "$PAR" >> "$LOG" 2>&1; RC=$?
    wait "$P1" || RC=$?
  else
    $PY -u t07d_to_run.py stageB --model "$MODEL" --q "$Q" --seed "$SEED" --kernel both --par "$PAR" >> "$LOG" 2>&1; RC=$?
  fi
  echo "end=$(date) rc=$RC" >> "$LOG"
  echo "line=$N rc=$RC $(date +%T)"
  return $RC
}
export -f run_line
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) stage$STAGE $TASKFILE lines $FIRST to $LAST npar=${NPAR:-4}"
seq "$FIRST" "$LAST" | xargs -P "${NPAR:-4}" -I{} bash -c 'run_line {}'
RC=$?
echo "end=$(date) rc=$RC"
exit $RC
