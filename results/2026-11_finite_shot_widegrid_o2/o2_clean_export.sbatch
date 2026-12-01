#!/bin/bash
#SBATCH --job-name=O2_ce
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o2_clean_export/logs/O2_ce_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o2_clean_export/logs/O2_ce_%A_%a.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
EXPORT_DIR="$REPO/work/o2_clean_export/export"
CLEAN_PARTS="$REPO/work/o2_clean_export/parts"
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python

SHARDS=(4 9 15 28 42 58)
SID=${SHARDS[$SLURM_ARRAY_TASK_ID]}

mkdir -p "$CLEAN_PARTS"
test -f "$EXPORT_DIR/results/2026-11_finite_shot_widegrid_o2/o2_run.py"
test -f "$EXPORT_DIR/qml_exact/data.py"
test -f "$EXPORT_DIR/qve/process.py"
echo "EXPORT_ASSERT_OK shard=$SID node=$(hostname) job=$SLURM_JOB_ID start=$(date)"

"$PY" -B -u "$EXPORT_DIR/results/2026-11_finite_shot_widegrid_o2/o2_run.py" \
  --shard "$SID" \
  --out "$CLEAN_PARTS" \
  --ckpt-dir "" \
  --repo-root "$EXPORT_DIR" \
  --pool-dir "$REPO/work/s5_scale" \
  --n_jobs "$SLURM_CPUS_PER_TASK"

echo "CE_SHARD_DONE shard=$SID end=$(date)"
