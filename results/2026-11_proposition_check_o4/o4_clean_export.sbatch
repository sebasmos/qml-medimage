#!/bin/bash
#SBATCH --job-name=O4_ce
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_clean_export/logs/O4_ce_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o4_clean_export/logs/O4_ce_%j.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
EXPORT_DIR="$REPO/work/o4_clean_export/export"
CLEAN_PARTS="$REPO/work/o4_clean_export/parts"
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python

mkdir -p "$CLEAN_PARTS"
test -f "$EXPORT_DIR/results/2026-11_proposition_check_o4/o4_audit_shard.py"
test -f "$EXPORT_DIR/qml_exact/kernels.py"
echo "EXPORT_ASSERT_OK node=$(hostname) job=${SLURM_JOB_ID:-local}"

for Q in 4 64 512; do
  "$PY" -B -W error::SyntaxWarning "$EXPORT_DIR/results/2026-11_proposition_check_o4/o4_audit_shard.py" \
    --q "$Q" --out "$CLEAN_PARTS" --repo-root "$EXPORT_DIR"
done
echo "CE_SHARDS_DONE"
