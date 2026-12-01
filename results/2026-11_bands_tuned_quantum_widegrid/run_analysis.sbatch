#!/bin/bash
# Analysis (no git here). Submit from the clone root:
#   sbatch results/2026-11_bands_tuned_quantum_widegrid/run_analysis.sbatch
#SBATCH --job-name=QE6_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qe6_bands_widegrid/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX=/tmp/qe6_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, see RUNBOOK amendment 2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
$PY -u results/2026-11_bands_tuned_quantum_widegrid/analyze.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
