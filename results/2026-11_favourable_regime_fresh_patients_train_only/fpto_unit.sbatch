#!/bin/bash
#SBATCH --job-name=QFPTO_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/gap5c_to_logs/%x_%A_%a.out
# Runs CHUNK_SIZE consecutive lines (default 1) from UNITS_FILE ("<source> <model> <q>").
set -euo pipefail
REPO_ROOT="${CLEAN_EXPORT_ROOT:-/orcd/pool/005/sebasmos/code/QML-MedImage-draft}"
cd "$REPO_ROOT/results/2026-11_favourable_regime_fresh_patients_train_only" || exit 1
export PYTHONDONTWRITEBYTECODE=1
if [ -n "${CLEAN_EXPORT_ROOT:-}" ]; then
  export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
UNITS_FILE="${UNITS_FILE:-units_prod.txt}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/2026-11_favourable_regime_fresh_patients_train_only/parts}"
CHUNK_SIZE="${CHUNK_SIZE:-1}"
TOTAL_LINES=$(wc -l < "$UNITS_FILE")
START_LINE=$(( SLURM_ARRAY_TASK_ID * CHUNK_SIZE + 1 ))
END_LINE=$(( START_LINE + CHUNK_SIZE - 1 ))
if [ "$END_LINE" -gt "$TOTAL_LINES" ]; then
  END_LINE="$TOTAL_LINES"
fi
N="${SLURM_CPUS_PER_TASK:-16}"
T="OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N"
T1="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"

echo "task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID lines=${START_LINE}..${END_LINE} cpus=$N host=$(hostname) restart=${SLURM_RESTART_COUNT:-0} start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
for LINE_NO in $(seq "$START_LINE" "$END_LINE"); do
  read -r SRC M Q <<< "$(sed -n "${LINE_NO}p" "$UNITS_FILE")"
  if [ -z "${SRC:-}" ]; then continue; fi
  TMP="/tmp/qgap5c_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${LINE_NO}"
  mkdir -p "$TMP"
  trap 'rm -rf "$TMP"' EXIT
  trap 'rm -rf "$TMP"; exit 143' TERM
  EXTRA_ARGS="${EXTRA_ARGS:-}"
  if [ -n "${CLEAN_EXPORT_ROOT:-}" ]; then
    CKPT_DIR="$TMP/ckpt"
    EXTRA_ARGS="$EXTRA_ARGS --assert-export-root $CLEAN_EXPORT_ROOT"
  else
    CKPT_DIR="${CKPT_DIR:-/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/gap5c_to_ckpt}"
  fi
  A="--source $SRC --model $M --q $Q --tmp $TMP --out $OUT_DIR --ckpt-dir $CKPT_DIR --n-jobs $N $EXTRA_ARGS"
  echo "--- line=$LINE_NO unit=$SRC $M $Q start=$(date -u +%Y-%m-%dT%H:%M:%SZ) ---"
  env $T $PY -u fpto_run.py --step build $A
  env $T1 $PY -u fpto_run.py --step svm $A --limit 7200
  env $T $PY -u fpto_run.py --step classical $A
  env $T $PY -u fpto_run.py --step mlp $A
  $PY -u fpto_run.py --step collect $A
  rm -rf "$TMP"
done
echo "done=1 end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
