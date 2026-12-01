#!/bin/bash
#SBATCH --job-name=QEXT_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/agg_%j.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/agg_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
"$PY" ext_aggregate.py --parts "$REPO/results/2026-11_favourable_regime_controls_ext/parts" --out .
