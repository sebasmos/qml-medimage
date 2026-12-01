#!/bin/bash
# Test of analyze.py before any production table is read: every table of analyze.py on the smoke units of one cell
# (RAD-DINO, q = 4; seed 0 stands in for seeds 0 to 9 and seed 10 for seeds 10 to 19); output in the smoke folder,
# outside git. Submit from the clone root:  sbatch results/2026-11_bands_two_repetition_widegrid/test_analysis.sbatch
#SBATCH --job-name=QFL_d2_test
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
export QFL_D2_ROOT=/orcd/pool/005/sebasmos/qfl_two_rep/d2_smoke QFL_D2_OUT=/orcd/pool/005/sebasmos/qfl_two_rep/d2_smoke/out
export QFL_D2_PARTIAL="rad-dino:4;0;10"
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
$PY -u results/2026-11_bands_two_repetition_widegrid/analyze.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
