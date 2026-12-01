#!/bin/bash
# Test of analyze.py before any production table is read: every mode on the smoke units of the same-node control
# (Atelectasis, RAD-DINO, q = 4 and 8; seeds 0 and 1 stand in for both seed sets). Output in the smoke folder, outside git.
#   sbatch results/2026-11_two_repetition_finding_labels_widegrid/test_analysis.sbatch
#SBATCH --job-name=QFL_e2_test
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632,node2805,node3207,node2003,node2010,node2501
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
R=/orcd/pool/005/sebasmos/qfl_two_rep/e2_smoke
export QFL_E2_ROOT=$R/same_node QFL_E2_OUT=$R/out QFL_E2_PARTIAL="Atelectasis;rad-dino;4,8;0,1;0,1" QFL_TMP=/tmp
A=results/2026-11_two_repetition_finding_labels_widegrid/analyze.py
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
for MODE in edges disc freeze holdout pooled20 compare; do
  echo "== $MODE start=$(date)"
  $PY -u $A "$MODE" || { echo "analyze $MODE FAILED"; RC=1; break; }
done
echo "exit=$RC end=$(date)"
exit $RC
