#!/bin/bash
#SBATCH --job-name=QEXT_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/smoke_%j.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/smoke_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
"$PY" ext_run.py --smoke --backend cpu --n-jobs "${SLURM_CPUS_PER_TASK:-8}" --machine orcd
