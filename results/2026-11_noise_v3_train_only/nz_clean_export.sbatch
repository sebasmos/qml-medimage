#!/bin/bash
#SBATCH --job-name=QNZT_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-2
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_train_only/logs/%x_%A_%a.out
set -euo pipefail
if [ -z "${CLEAN_EXPORT_ROOT:-}" ] || [ -z "${CLEAN_OUT_DIR:-}" ] || [ -z "${CLEAN_WORK_DIR:-}" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT, CLEAN_OUT_DIR, and CLEAN_WORK_DIR must be set" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CLEAN_EXPORT_ROOT"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export QNZ_WORK="$CLEAN_WORK_DIR"
cd "$CLEAN_EXPORT_ROOT/results/2026-11_noise_v3_train_only"
TASK_SETS=("0,30" "10,40" "20,50")
T="${TASK_SETS[$SLURM_ARRAY_TASK_ID]}"
echo "array=$SLURM_ARRAY_TASK_ID tasks=$T job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
"/orcd/pool/005/sebasmos/envs/qml-medimage-aer/bin/python" -u nz_to_run.py --tasks "$T" --threads "$SLURM_CPUS_PER_TASK" --out "$CLEAN_OUT_DIR" --work-dir "$CLEAN_WORK_DIR" --assert-export-root "$CLEAN_EXPORT_ROOT"
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
