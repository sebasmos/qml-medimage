#!/bin/bash
# Analysis (no git here). Submit from the clone root, MODES as a space-separated list:
#   sbatch --export=ALL,MODES="replay disc freeze" results/2026-11_two_repetition_finding_labels/run_analysis.sbatch
#   (commit and push the tables of seeds 0 to 9 and freeze.json, then)
#   sbatch --export=ALL,MODES="holdout pooled20 compare" results/2026-11_two_repetition_finding_labels/run_analysis.sbatch
#SBATCH --job-name=QFL_d1_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) modes=${MODES:-disc freeze}"
RC=0
for MODE in ${MODES:-disc freeze}; do
  echo "== $MODE start=$(date)"
  if [ "$MODE" = recount ]; then
    $PY -u results/2026-11_two_repetition_finding_labels/recount.py || { echo "recount FAILED"; RC=1; break; }
  elif [ "$MODE" = readme ]; then
    $PY -u results/2026-11_two_repetition_finding_labels/make_readme.py || { echo "make_readme FAILED"; RC=1; break; }
  else
    $PY -u results/2026-11_two_repetition_finding_labels/analyze.py "$MODE" || { echo "analyze $MODE FAILED"; RC=1; break; }
  fi
done
echo "exit=$RC end=$(date)"
exit $RC
