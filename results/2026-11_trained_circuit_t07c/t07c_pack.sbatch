#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qml_t07c_private/logs/%x_%j.log
# T07c packed worker (CPU only): runs the lines FIRST..LAST of TASKFILE, 4 at a time with 4 threads each (the 4-core, 16 GB task shape of the RUNBOOK).
# Packed because the account sits at its job submit limit (amendment 2). Job name and time limit come from submit_all.sh.
#   STAGE=stage1  lines: model q seed gain        STAGE=stage2  lines: model q seed
# Resumable: finished tasks are skipped, a preempted training continues from its last checkpoint.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07c
export PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export LOGD=/orcd/pool/005/sebasmos/qml_t07c_private/logs
cd $D || exit 2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export STAGE TASKFILE
run_line() {
  N=$1
  read MODEL Q SEED GAIN < <(sed -n "${N}p" $TASKFILE)
  LOG=$LOGD/${SLURM_JOB_NAME}_${TASKFILE%.tsv}_line${N}.log
  echo "job=$SLURM_JOB_ID line=$N host=$(hostname) start=$(date) $STAGE $MODEL q=$Q seed=$SEED gain=$GAIN" >> $LOG
  if [ "$STAGE" = stage1 ]; then
    $PY -u run_t07c.py stage1 --model $MODEL --q $Q --seed $SEED --gain $GAIN >> $LOG 2>&1
  else
    $PY -u run_t07c.py stage2 --model $MODEL --q $Q --seed $SEED >> $LOG 2>&1
  fi
  RC=$?
  echo "end=$(date) rc=$RC" >> $LOG
  echo "line=$N rc=$RC $(date +%T)"
  return $RC
}
export -f run_line
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) $STAGE $TASKFILE lines $FIRST to $LAST"
seq $FIRST $LAST | xargs -P 4 -I{} bash -c 'run_line {}'
RC=$?
echo "end=$(date) rc=$RC"
exit $RC
