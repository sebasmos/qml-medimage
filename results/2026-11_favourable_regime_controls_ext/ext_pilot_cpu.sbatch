#!/bin/bash
#SBATCH --job-name=QEXT_pcpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --requeue
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/pcpu_%x_%A_%a.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/qml_scratch/item_a_logs/pcpu_%x_%A_%a.err

set -euo pipefail
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
"$PY" ext_run.py \
  --stage "${STAGE:?STAGE required}" \
  --units-file pilot_units.json \
  --pilot-key pilot_20_units \
  --task "${SLURM_ARRAY_TASK_ID:?}" \
  --n-tasks "${N_TASKS:?N_TASKS required}" \
  --backend cpu \
  --n-jobs "${SLURM_CPUS_PER_TASK:-8}" \
  --out "${OUT_DIR:?OUT_DIR required}" \
  --machine orcd
