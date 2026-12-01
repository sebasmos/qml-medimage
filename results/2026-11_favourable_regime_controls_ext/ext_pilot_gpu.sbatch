#!/bin/bash
#SBATCH --job-name=QEXT_pgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/pgpu_%x_%A_%a.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/pgpu_%x_%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
if [ "${RUN_SELFTEST:-0}" = "1" ]; then
  "$PY" ext_run.py --selftest --backend gpu
fi
"$PY" ext_run.py \
  --stage "${STAGE:?STAGE required}" \
  --units-file pilot_units.json \
  --pilot-key pilot_20_units \
  --task "${SLURM_ARRAY_TASK_ID:?}" \
  --n-tasks "${N_TASKS:?N_TASKS required}" \
  --backend gpu \
  --n-jobs "${SLURM_CPUS_PER_TASK:-4}" \
  --out "${OUT_DIR:?OUT_DIR required}" \
  --machine orcd
