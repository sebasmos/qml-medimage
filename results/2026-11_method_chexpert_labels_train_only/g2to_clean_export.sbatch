#!/bin/bash
#SBATCH --job-name=QG2_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --array=0-11
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_chexpert_labels_train_only/logs/%x_%A_%a.out
set -e
if [ -z "$CLEAN_EXPORT_ROOT" ] || [ -z "$CLEAN_OUT_CORE" ] || [ -z "$CLEAN_OUT_NULL" ] || [ -z "$CLEAN_OUT_S1" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT, CLEAN_OUT_CORE, CLEAN_OUT_NULL, CLEAN_OUT_S1 must be set" >&2
  exit 2
fi
cd "$CLEAN_EXPORT_ROOT/results/2026-11_method_chexpert_labels_train_only" || exit 1
export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
MODELS=(medsiglip-448-v2 rad-dino xraysiglip)
QS=(4 8 16)
T=$SLURM_ARRAY_TASK_ID
echo "task=$T job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ "$T" -lt 9 ]; then
  MODEL=${MODELS[$((T / 3))]}
  Q=${QS[$((T % 3))]}
  "$PY" -u g2to_run.py compute --model "$MODEL" --q "$Q" --seeds 0 --out "$CLEAN_OUT_CORE" --n_jobs "$SLURM_CPUS_PER_TASK" --assert-export-root "$CLEAN_EXPORT_ROOT"
  "$PY" -u g2to_run.py compute --null --model "$MODEL" --q "$Q" --seeds 0 --out "$CLEAN_OUT_NULL" --n_jobs "$SLURM_CPUS_PER_TASK" --assert-export-root "$CLEAN_EXPORT_ROOT"
else
  IDX=$((T - 9 + 1))
  LABEL=$(sed -n "${IDX}p" s1_labels.txt)
  if [ -n "$LABEL" ]; then
    "$PY" -u g2to_run.py s1 --label "$LABEL" --q 8 --seeds 0 --out "$CLEAN_OUT_S1" --n_jobs "$SLURM_CPUS_PER_TASK" --assert-export-root "$CLEAN_EXPORT_ROOT"
  fi
fi
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
