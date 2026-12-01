#!/bin/bash
#SBATCH --job-name=recomp_indep
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_main_analysis_ledger/logs/recomp_indep_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_main_analysis_ledger/logs/recomp_indep_%j.err

set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=$HOME/.conda/envs/qml-medimage/bin/python
cd "$REPO"
echo "Host: $(hostname) Date: $(date -Iseconds) Commit: $(git rev-parse HEAD)"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PY" -B results/2026-11_main_analysis_ledger/recompute_independent.py
