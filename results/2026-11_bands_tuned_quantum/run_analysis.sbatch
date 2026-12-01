#!/bin/bash
# Analysis (no git here). Submit from the clone root, MODES as a space-separated list:
#   sbatch --export=ALL,MODES="edge disc freeze" results/2026-11_bands_tuned_quantum/run_analysis.sbatch
#   (commit and push the discovery files and freeze.json, then)
#   sbatch --export=ALL,MODES="holdout pooled20 compare" results/2026-11_bands_tuned_quantum/run_analysis.sbatch
#SBATCH --job-name=QTQ_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qtq_bands_tuned/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
RC=0
for MODE in ${MODES:-edge disc freeze}; do
  echo "== analyze $MODE start=$(date)"
  $PY -u results/2026-11_bands_tuned_quantum/analyze.py "$MODE" || { echo "analyze $MODE FAILED"; RC=1; break; }
done
echo "exit=$RC end=$(date)"
exit $RC
