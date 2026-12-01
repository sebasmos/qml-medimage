#!/bin/bash
#SBATCH --job-name=QRD_prov
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_prov_%j.log
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_prov_%j.log
set -uo pipefail

REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_repro_determinism_check"
WORK="${SLURM_TMPDIR:-/tmp}/rd_export_${SLURM_JOB_ID}"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
PY_EMB="/orcd/pool/005/sebasmos/envs/qml-embed/bin/python"
PLAN="${PLAN_JSON:-$DIR/task_plan.json}"
TID="${TASK_ID:?TASK_ID required}"
mkdir -p "$DIR/logs" "$DIR/parts" "$WORK"
trap 'rm -rf "$WORK"' EXIT

export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1

echo "prov_task=$TID job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK work_tmp=$WORK start=$(date -Is)"
"$PY" -B -u "$DIR/rd_select.py" --folders "2026-11_pool_provenance" --export-clean --work-base "$WORK" || exit 1

LINES=$("$PY_EMB" -B -c "
import json
plan = json.load(open('$PLAN'))
t = [x for x in plan['tasks'] if int(x['task_id']) == int('$TID')][0]
for u in t['units']:
    print('\t'.join([u['folder'], u['unit_id'], str(int(u['is_det_5pct'])), str(u['orig_node'])]))
")

RC=0
N_DONE=0
while IFS=$'\t' read -r FOLDER UNIT_ID IS_DET ORIG_NODE; do
  [ -z "$FOLDER" ] && continue
  N_DONE=$((N_DONE + 1))
  EXP="$WORK/$FOLDER/export"
  RD_EXPORT="$EXP" PYTHONPATH="$DIR/pyhook:$EXP" \
    "$PY_EMB" -B -u "$DIR/rd_run.py" \
      --folder "$FOLDER" --unit-id "$UNIT_ID" --run-label run_a \
      --export-root "$EXP" --out-dir "$DIR/parts/$FOLDER/run_a" \
      --orig-node "$ORIG_NODE" --n-jobs "$SLURM_CPUS_PER_TASK" 2>&1 \
    | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^Notes:\|can be ignored\|LOAD REPORT"
  [ "${PIPESTATUS[0]}" -ne 0 ] && RC=1

  if [ "$IS_DET" = "1" ]; then
    RD_EXPORT="$EXP" PYTHONPATH="$DIR/pyhook:$EXP" \
      "$PY_EMB" -B -u "$DIR/rd_run.py" \
        --folder "$FOLDER" --unit-id "$UNIT_ID" --run-label run_b \
        --export-root "$EXP" --out-dir "$DIR/parts/$FOLDER/run_b" \
        --orig-node "$ORIG_NODE" --n-jobs "$SLURM_CPUS_PER_TASK" 2>&1 \
      | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^Notes:\|can be ignored\|LOAD REPORT"
    [ "${PIPESTATUS[0]}" -ne 0 ] && RC=1
  fi
done <<< "$LINES"
if [ "$N_DONE" -eq 0 ]; then echo "ERROR: 0 units processed for prov task $TID"; RC=1; fi

echo "prov_task=$TID units=$N_DONE exit=$RC end=$(date -Is)"
exit $RC
