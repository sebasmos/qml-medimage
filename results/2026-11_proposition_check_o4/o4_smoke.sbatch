#!/bin/bash
#SBATCH --job-name=O4_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_proposition_logs/O4_smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_proposition_logs/O4_smoke_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
SCRIPT="$REPO/results/2026-11_proposition_check_o4/o4_audit_shard.py"
OUT="$REPO/work/o4_proposition_logs/smoke"

mkdir -p "$OUT"
echo "Node: $(hostname) Job: ${SLURM_JOB_ID:-local}"
for Q in 1 2 8 64 1152; do
  "$PY" -B -W error::SyntaxWarning "$SCRIPT" --q "$Q" --out "$OUT" --repo-root "$REPO" --smoke
done
echo "SMOKE_ALL_OK"
