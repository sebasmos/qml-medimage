#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qml_t07d_private/logs/%x_%j.log
# T07d worker (CPU only). Job name, cores, memory, time limit and the variables below come from submit_all.sh.
#   STAGE=A|B   TASKFILE (lines: model q seed)
#   array job: the array index is the line of TASKFILE; otherwise the lines FIRST..LAST run NPAR at a time (default 4)
#   PAR      worker processes of one task (0: none); the values do not depend on it (checked in the smoke test)
#   THREADS  threads of the numerical libraries per process
#   SPLIT=1  stage B: the fidelity and the projected training of a run are two processes side by side
# Resumable: finished tasks are skipped, a training continues from its last checkpoint (every 10 iterations), tuned rows are kept.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07d
export PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export LOGD=/orcd/pool/005/sebasmos/qml_t07d_private/logs
cd $D || exit 2
# compiled Python files go to a folder on the node, not to the __pycache__ folders of the shared tree (RUNBOOK amendment 3)
export PYTHONPYCACHEPREFIX=/tmp/qe3_pyc_${SLURM_JOB_ID:-x}
T=${THREADS:-4}
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export STAGE TASKFILE PAR=${PAR:-0} SPLIT=${SPLIT:-0}
run_line() {
  N=$1
  read MODEL Q SEED < <(sed -n "${N}p" $TASKFILE)
  LOG=$LOGD/${SLURM_JOB_NAME}_${TASKFILE%.tsv}_line${N}.log
  echo "job=$SLURM_JOB_ID line=$N host=$(hostname) start=$(date) stage$STAGE $MODEL q=$Q seed=$SEED par=$PAR split=$SPLIT" >> $LOG
  if [ "$STAGE" = A ]; then
    $PY -u run_t07d.py stageA --model $MODEL --q $Q --seed $SEED --par $PAR >> $LOG 2>&1; RC=$?
  elif [ "$SPLIT" = 1 ]; then
    $PY -u run_t07d.py stageB --model $MODEL --q $Q --seed $SEED --kernel pqk >> ${LOG%.log}_pqk.log 2>&1 &
    P1=$!
    $PY -u run_t07d.py stageB --model $MODEL --q $Q --seed $SEED --kernel fid --par $PAR >> $LOG 2>&1; RC=$?
    wait $P1 || RC=$?
  else
    $PY -u run_t07d.py stageB --model $MODEL --q $Q --seed $SEED --kernel both --par $PAR >> $LOG 2>&1; RC=$?
  fi
  echo "end=$(date) rc=$RC" >> $LOG
  echo "line=$N rc=$RC $(date +%T)"
  return $RC
}
export -f run_line
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) stage$STAGE $TASKFILE array=${SLURM_ARRAY_TASK_ID:-none} lines ${FIRST:-} to ${LAST:-}"
if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
  run_line $SLURM_ARRAY_TASK_ID; RC=$?
else
  seq $FIRST $LAST | xargs -P ${NPAR:-4} -I{} bash -c 'run_line {}'; RC=$?
fi
echo "end=$(date) rc=$RC"
exit $RC
