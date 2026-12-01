#!/bin/bash
#SBATCH --job-name=QLV2_ce
#SBATCH --partition=mit_quicktest,mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_tier3_labels_v2_train_only/logs/%x_%A_%a.out
set -e
if [ -z "$CLEAN_EXPORT_ROOT" ] || [ -z "$CLEAN_OUT_DIR" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR must be set" >&2
  exit 2
fi
cd "$CLEAN_EXPORT_ROOT/results/2026-11_tier3_labels_v2_train_only" || exit 1
export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
echo "task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u lv2to_run.py \
  --index "$SLURM_ARRAY_TASK_ID" --seeds 0 \
  --out "$CLEAN_OUT_DIR" \
  --assert-export-root "$CLEAN_EXPORT_ROOT"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
