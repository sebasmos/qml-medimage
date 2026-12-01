#!/bin/bash
#SBATCH --job-name=QFOM_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-9
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_other_maps_train_only/logs/%x_%A_%a.out
# 10% path-scoped clean-export cross-node check (200/2,000 units: 10 maps x seeds 0,10 x 2 enc x 5 q).
# Requires CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR exported at sbatch time, and --exclude including
# both exclude_nodes.txt (newlines stripped) and production hostnames of seed 0 and seed 10.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
if [ -z "${CLEAN_EXPORT_ROOT:-}" ] || [ -z "${CLEAN_OUT_DIR:-}" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR must be set" >&2
  exit 2
fi
MAPS=(bsp_b0.5 bsp_b0.25 bsp_r3 zz_r1_b1 zz_r1_b0.5 zz_r2_b1 zz_r2_b0.5 proj_bsp hwe_r2_b1 hwe_r2_b0.5)
VAR="${MAPS[$SLURM_ARRAY_TASK_ID]}"
cd "$CLEAN_EXPORT_ROOT/results/2026-11_favourable_regime_other_maps_train_only"
export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "task=$SLURM_ARRAY_TASK_ID variant=$VAR job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fom_run.py \
  --variant "$VAR" \
  --seeds 0,10 \
  --n_jobs "$SLURM_CPUS_PER_TASK" \
  --out "$CLEAN_OUT_DIR" \
  --part-name "${VAR}_s00_10_clean.csv" \
  --assert-export-root "$CLEAN_EXPORT_ROOT"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
