#!/bin/bash
#SBATCH --job-name=O4_prod
#SBATCH --partition=mit_preemptable
#SBATCH --array=0-22
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_proposition_logs/O4_prod_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_proposition_logs/O4_prod_%A_%a.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
SCRIPT="$REPO/results/2026-11_proposition_check_o4/o4_audit_shard.py"
OUT="$REPO/results/2026-11_proposition_check_o4/parts"

mkdir -p "$OUT"
echo "Node: $(hostname) Job: ${SLURM_JOB_ID:-local} ArrayTask: ${SLURM_ARRAY_TASK_ID}"
"$PY" -B -W error::SyntaxWarning "$SCRIPT" --shard-id "${SLURM_ARRAY_TASK_ID}" --out "$OUT" --repo-root "$REPO"
