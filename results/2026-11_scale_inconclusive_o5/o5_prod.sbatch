#!/bin/bash
#SBATCH --job-name=O5_prod
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o5_scale_inconclusive/logs/o5_prod_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o5_scale_inconclusive/logs/o5_prod_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$REPO"
$PY -B -W error::SyntaxWarning results/2026-11_scale_inconclusive_o5/o5_build.py \
    --repo-root "$REPO" \
    --out-dir "$REPO/results/2026-11_scale_inconclusive_o5"
$PY -B -W error::SyntaxWarning results/2026-11_scale_inconclusive_o5/recompute_independent.py
