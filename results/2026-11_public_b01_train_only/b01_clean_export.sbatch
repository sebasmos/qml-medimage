#!/bin/bash
#SBATCH --job-name=QB01_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-3
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_public_b01_train_only/logs/%x_%A_%a.out
set -euo pipefail
if [ -z "${CLEAN_EXPORT_ROOT:-}" ] || [ -z "${CLEAN_OUT_ROOT:-}" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_ROOT must be set" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CLEAN_EXPORT_ROOT:$CLEAN_EXPORT_ROOT/results/2026-11_method_hybrid_kernels_pqk"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$CLEAN_EXPORT_ROOT/results/2026-11_public_b01_train_only"
echo "group=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u b01_run.py --clean-export-group "$SLURM_ARRAY_TASK_ID" --out-root "$CLEAN_OUT_ROOT" --assert-export-root "$CLEAN_EXPORT_ROOT"
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
