#!/bin/bash
# Test of analyze.py before any production table is read: every table on the smoke units of one cell (RAD-DINO, q = 4;
# seed 0 stands in for seeds 0 to 9 and seed 10 for seeds 10 to 19). The two smoke folders are linked into one test
# folder first. Output in the smoke folder, outside git.
#   sbatch results/2026-11_bands_two_repetition_edges/test_analysis.sbatch
#SBATCH --job-name=QFL_e1_test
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
R=/orcd/pool/005/sebasmos/qfl_two_rep/e1_smoke
for P in train_only transductive; do
  for K in work/r1/grid work/r1/fits private/r1; do
    mkdir -p $R/test_root/$K/$P
    for F in $R/same_node/$K/$P/rad-dino_q4_s0.* $R/cross/$K/$P/rad-dino_q4_s10.*; do ln -sf $F $R/test_root/$K/$P/; done
  done
done
export QFL_E1_ROOT=$R/test_root QFL_E1_OUT=$R/out QFL_D2_PARTIAL="rad-dino:4;0;10"
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
$PY -u results/2026-11_bands_two_repetition_edges/analyze.py edges || RC=1
$PY -u results/2026-11_bands_two_repetition_edges/analyze.py analyze || RC=1
echo "exit=$RC end=$(date)"
exit $RC
