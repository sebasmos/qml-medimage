#!/bin/bash
#SBATCH --job-name=O2_agg
#SBATCH --partition=mit_quicktest,mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_widegrid_o2/logs/O2_agg_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_widegrid_o2/logs/O2_agg_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
OUT="$REPO/results/2026-11_finite_shot_widegrid_o2"
cd "$REPO" || exit 2
echo "node=$(hostname) job=$SLURM_JOB_ID start=$(date)"
"$PY" -B -u "$OUT/o2_aggregate.py"
"$PY" -B -u "$OUT/recompute_independent.py"
if [ -d "$REPO/work/o2_clean_export/parts" ]; then
  EC=$(cat "$OUT/export_commit.txt")
  "$PY" -B -u "$OUT/o2_clean_export.py" \
    --prod-parts "$OUT/parts" \
    --clean-parts "$REPO/work/o2_clean_export/parts" \
    --export-commit "$EC" \
    --out "$OUT"
fi
echo "end=$(date)"
