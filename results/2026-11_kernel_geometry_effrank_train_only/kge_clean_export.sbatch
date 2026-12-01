#!/bin/bash
#SBATCH --job-name=QKGE_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_kernel_geometry_effrank_train_only/logs/%x_%j.out
set -euo pipefail
if [ -z "${CLEAN_EXPORT_ROOT:-}" ] || [ -z "${CLEAN_OUT_DIR:-}" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR must be set" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CLEAN_EXPORT_ROOT"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$CLEAN_EXPORT_ROOT/results/2026-11_kernel_geometry_effrank_train_only"
echo "job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u kge_run.py --all-cells --seeds 0 --out "$CLEAN_OUT_DIR" --assert-export-root "$CLEAN_EXPORT_ROOT"
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
