#!/bin/bash
#SBATCH --job-name=QRD_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_unit_%j.log
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_unit_%j.log
set -uo pipefail

REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_repro_determinism_check"
WORK="${SLURM_TMPDIR:-/tmp}/rd_export_${SLURM_JOB_ID}"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
PLAN="${PLAN_JSON:-$DIR/task_plan.json}"
TASKS="${TASKS:?TASKS (space-separated task_ids) required}"
mkdir -p "$DIR/logs" "$DIR/parts" "$WORK"
trap 'rm -rf "$WORK"' EXIT

echo "tasks=$TASKS job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK work_tmp=$WORK start=$(date -Is)"
export PYTHONDONTWRITEBYTECODE=1

FOLDERS_CSV=$("$PY" -B -c "
import json
plan = json.load(open('$PLAN'))
tids = {int(x) for x in '$TASKS'.split()}
fs = sorted({u['folder'] for t in plan['tasks'] if int(t['task_id']) in tids for u in t['units']})
print(','.join(fs))
")
"$PY" -B -u "$DIR/rd_select.py" --folders "$FOLDERS_CSV" --export-clean --work-base "$WORK" || exit 1

RC=0
N_DONE=0
for TID in $TASKS; do
  LINES=$("$PY" -B -c "
import json
plan = json.load(open('$PLAN'))
t = [x for x in plan['tasks'] if int(x['task_id']) == int('$TID')][0]
for u in t['units']:
    print('\t'.join([u['folder'], u['unit_id'], str(int(u['is_det_5pct'])), str(u['orig_node']), str(t['omp_mode'])]))
")
  while IFS=$'\t' read -r FOLDER UNIT_ID IS_DET ORIG_NODE OMP_MODE; do
    [ -z "$FOLDER" ] && continue
    N_DONE=$((N_DONE + 1))
    EXP="$WORK/$FOLDER/export"
    if [ "$OMP_MODE" = "auto" ]; then
      export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    else
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    fi
    RD_EXPORT="$EXP" PYTHONPATH="$DIR/pyhook:$EXP" \
      "$PY" -B -u "$DIR/rd_run.py" \
        --folder "$FOLDER" --unit-id "$UNIT_ID" --run-label run_a \
        --export-root "$EXP" --out-dir "$DIR/parts/$FOLDER/run_a" \
        --orig-node "$ORIG_NODE" --n-jobs "$SLURM_CPUS_PER_TASK" || RC=1
    if [ "$IS_DET" = "1" ]; then
      RD_EXPORT="$EXP" PYTHONPATH="$DIR/pyhook:$EXP" \
        "$PY" -B -u "$DIR/rd_run.py" \
          --folder "$FOLDER" --unit-id "$UNIT_ID" --run-label run_b \
          --export-root "$EXP" --out-dir "$DIR/parts/$FOLDER/run_b" \
          --orig-node "$ORIG_NODE" --n-jobs "$SLURM_CPUS_PER_TASK" || RC=1
    fi
  done <<< "$LINES"
done
if [ "$N_DONE" -eq 0 ]; then echo "ERROR: 0 units processed for tasks $TASKS"; RC=1; fi

echo "tasks=$TASKS units=$N_DONE exit=$RC end=$(date -Is)"
exit $RC
