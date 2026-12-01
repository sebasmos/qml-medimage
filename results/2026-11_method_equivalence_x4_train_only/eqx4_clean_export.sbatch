#!/bin/bash
#SBATCH --job-name=QEQ4_ce
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_equivalence_x4_train_only/logs/%x_%j.out
set -euo pipefail
if [ -z "${CLEAN_EXPORT_ROOT:-}" ] || [ -z "${CLEAN_OUT_DIR:-}" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR must be set" >&2
  exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CLEAN_EXPORT_ROOT"
cd "$CLEAN_EXPORT_ROOT/results/2026-11_method_equivalence_x4_train_only"
echo "job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u eqx4_run.py --data-root "$CLEAN_EXPORT_ROOT" --out "$CLEAN_OUT_DIR" --assert-export-root "$CLEAN_EXPORT_ROOT"
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
