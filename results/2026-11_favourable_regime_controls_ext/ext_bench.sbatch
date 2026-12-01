#!/bin/bash
#SBATCH --job-name=QEXT_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/bench_%x_%j.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/bench_%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
"$PY" ext_thread_bench.py \
  --stage "${STAGE:?STAGE required}" \
  --threads "${THREADS:?THREADS required}" \
  --out-dir "/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_bench"
