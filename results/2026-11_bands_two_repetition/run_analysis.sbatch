#!/bin/bash
# Analysis (no git here). Submit from the clone root, MODES as a space-separated list:
#   sbatch --export=ALL,MODES="disc freeze" results/2026-11_bands_two_repetition/run_analysis.sbatch
#   (commit and push the discovery files and freeze.json, then)
#   sbatch --export=ALL,MODES="holdout pooled20 compare" results/2026-11_bands_two_repetition/run_analysis.sbatch
#SBATCH --job-name=QR2_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qr2_bands/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) modes=${MODES:-disc freeze}"
RC=0
for MODE in ${MODES:-disc freeze}; do
  echo "== analyze $MODE start=$(date)"
  $PY -u results/2026-11_bands_two_repetition/analyze.py "$MODE" || { echo "analyze $MODE FAILED"; RC=1; break; }
done
echo "exit=$RC end=$(date)"
exit $RC
