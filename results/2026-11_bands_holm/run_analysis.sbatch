#!/bin/bash
# Aggregation of both arms (no git here). Submit from the clone root after, or dependent on, the two arrays:
#   sbatch --dependency=afterany:<disc id>:<holdout id> results/2026-11_bands_holm/run_analysis.sbatch
#SBATCH --job-name=QBA_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_holm/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
RC=0
for MODE in ${MODES:-disc holdout pooled20 compare}; do
  echo "== analyze $MODE start=$(date)"
  $PY -u results/2026-11_bands_holm/analyze.py "$MODE" || { echo "analyze $MODE FAILED"; RC=1; }
done
echo "exit=$RC end=$(date)"
exit $RC
