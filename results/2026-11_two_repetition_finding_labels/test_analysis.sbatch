#!/bin/bash
# Test of analyze.py before any production table is read (RUNBOOK section 9):
#  1. replay: the statistics of analyze.py on the STORED insurance units against the tracked tables of
#     results/2026-11_bands_two_repetition (writes replay_check.csv; stops if a number differs)
#  2. every mode of analyze.py on the smoke units of one label and one encoder (seeds 0 and 1 stand in for both
#     seed sets); output in the smoke folder, outside git
# Submit from the clone root:  sbatch results/2026-11_two_repetition_finding_labels/test_analysis.sbatch
#SBATCH --job-name=QFL_d1_test
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
A=results/2026-11_two_repetition_finding_labels/analyze.py
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
$PY -u $A replay || RC=1
export QFL_D1_ROOT=/orcd/pool/005/sebasmos/qfl_two_rep/d1_smoke QFL_D1_OUT=/orcd/pool/005/sebasmos/qfl_two_rep/d1_smoke/out
export QFL_D1_PARTIAL="Atelectasis;rad-dino;4,8;0,1;0,1"
for MODE in disc freeze holdout pooled20 compare; do
  echo "== $MODE start=$(date)"
  $PY -u $A "$MODE" || { echo "analyze $MODE FAILED"; RC=1; break; }
done
echo "exit=$RC end=$(date)"
exit $RC
