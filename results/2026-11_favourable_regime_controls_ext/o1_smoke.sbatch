#!/bin/bash
#SBATCH --job-name=O1_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o1_logs/smoke_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o1_logs/smoke_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export TRITON_CACHE_DIR="${TMPDIR}/triton_${USER}_${SLURM_JOB_ID:-0}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR}/inductor_${USER}_${SLURM_JOB_ID:-0}"

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" o1_run.py --smoke-equiv --n-jobs "${SLURM_CPUS_PER_TASK:-8}" --machine orcd
