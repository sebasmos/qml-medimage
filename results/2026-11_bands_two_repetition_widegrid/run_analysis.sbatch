#!/bin/bash
# Analysis (no git here). Submit from the clone root, MODES as a space-separated list (default: analyze):
#   sbatch results/2026-11_bands_two_repetition_widegrid/run_analysis.sbatch
#   sbatch --export=ALL,MODES="recount readme" results/2026-11_bands_two_repetition_widegrid/run_analysis.sbatch
#SBATCH --job-name=QFL_d2_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
D=results/2026-11_bands_two_repetition_widegrid
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) modes=${MODES:-analyze}"
RC=0
for MODE in ${MODES:-analyze}; do
  echo "== $MODE start=$(date)"
  case "$MODE" in
    analyze) $PY -u $D/analyze.py || { echo "analyze FAILED"; RC=1; break; } ;;
    recount) $PY -u $D/recount.py || { echo "recount FAILED"; RC=1; break; } ;;
    readme)  $PY -u $D/make_readme.py || { echo "make_readme FAILED"; RC=1; break; } ;;
    *) echo "unknown mode $MODE"; RC=1; break ;;
  esac
done
echo "exit=$RC end=$(date)"
exit $RC
