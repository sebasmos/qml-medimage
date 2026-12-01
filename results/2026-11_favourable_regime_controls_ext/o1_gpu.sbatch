#!/bin/bash
#SBATCH --job-name=O1_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o1_logs/gpu_%x_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o1_logs/gpu_%x_%A_%a.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export TRITON_CACHE_DIR="${TMPDIR}/triton_${USER}_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR}/inductor_${USER}_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY="$HOME/.conda/envs/qml-medimage/bin/python"
cd "$REPO/results/2026-11_favourable_regime_controls_ext"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ "${RUN_SMOKE_FIRST:-0}" = "1" ] && [ "${SLURM_ARRAY_TASK_ID:-0}" = "0" ] && [ ! -f "pilots/o1_gpu_equivalence.json" ]; then
  "$PY" o1_run.py --smoke-equiv --n-jobs "${SLURM_CPUS_PER_TASK:-8}" --machine orcd
fi
EXTRA_ARGS=()
if [ -n "${DESIGN:-}" ]; then EXTRA_ARGS+=(--design "$DESIGN"); fi
if [ -n "${PARTITION_TAG:-}" ]; then EXTRA_ARGS+=(--partition-tag "$PARTITION_TAG"); fi
if [ "${NO_TRITON:-0}" = "1" ]; then EXTRA_ARGS+=(--no-triton); fi
"$PY" o1_run.py \
  --stage "${STAGE:?STAGE required}" \
  --assignments o1_unit_assignments.csv \
  --machine orcd \
  --task "${SLURM_ARRAY_TASK_ID:?}" \
  --n-tasks "${N_TASKS:?N_TASKS required}" \
  --shard-tag "${SHARD_PREFIX:-s}${SLURM_ARRAY_TASK_ID}" \
  --backend gpu \
  --gpu-workers "${GPU_WORKERS:-2}" \
  --out "$REPO/results/2026-11_favourable_regime_controls_ext/o1_parts" \
  "${EXTRA_ARGS[@]}"
