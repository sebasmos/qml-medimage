#!/bin/bash
#SBATCH --job-name=O3_ce
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o3_patient_intervals/logs/o3_ce_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o3_patient_intervals/logs/o3_ce_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
EXPORT_DIR="$REPO/work/o3_clean_export/export"
CLEAN_PARTS="$REPO/work/o3_clean_export/parts"
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python

cd "$EXPORT_DIR"
$PY -B -W error::SyntaxWarning results/2026-11_patient_intervals_o3/o3_run_shard.py \
  --shard 0 --repo-root "$EXPORT_DIR" --work-root "$REPO/work" \
  --out-csv "$CLEAN_PARTS/shard_00_t07c_to.csv"
$PY -B -W error::SyntaxWarning results/2026-11_patient_intervals_o3/o3_run_shard.py \
  --shard 2 --repo-root "$EXPORT_DIR" --work-root "$REPO/work" \
  --out-csv "$CLEAN_PARTS/shard_02_hybrid_b_c13.csv"
