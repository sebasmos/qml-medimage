#!/bin/bash
#SBATCH --job-name=QFB1_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0,10
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_b1_train_only/logs/%x_%A_%a.out
# 10% clean-export cross-node check (20/200 units: seeds 0 and 10, both encoders, five q).
# Requires CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR exported at sbatch time, and --exclude including
# both exclude_nodes.txt and the production hostnames of seeds 0 and 10.
set -e
if [ -z "$CLEAN_EXPORT_ROOT" ] || [ -z "$CLEAN_OUT_DIR" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR must be set" >&2
  exit 2
fi
cd "$CLEAN_EXPORT_ROOT/results/2026-11_favourable_regime_b1_train_only" || exit 1
export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fb1_run.py \
  --seed "$SLURM_ARRAY_TASK_ID" \
  --n_jobs "$SLURM_CPUS_PER_TASK" \
  --out "$CLEAN_OUT_DIR" \
  --assert-export-root "$CLEAN_EXPORT_ROOT"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
