#!/bin/bash
# Numerical check of the small-angle form of the kernel (CPU, minutes). Submit from the clone root:
#   smoke:       sbatch --export=ALL,MODE=smoke results/2026-11_proposition_check/prop_check.sbatch
#   production:  sbatch results/2026-11_proposition_check/prop_check.sbatch
# The smoke run writes outside the repository; the production run writes the aggregate files into this folder.
#SBATCH --job-name=PRC_propcheck
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/prc_prop_check/logs/%x_%j.log
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
# amendment of 15 Nov 2026: bytecode cache on the node, not on the shared file system; the run is resumable
export PYTHONPYCACHEPREFIX=/tmp/prc_pyc_${SLURM_JOB_ID:-$$}
echo "mode=${MODE:-production} host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
if [ "${MODE:-production}" = smoke ]; then
  "$PY" -u results/2026-11_proposition_check/prop_check.py --smoke --out /orcd/pool/005/sebasmos/prc_prop_check/smoke_${SLURM_JOB_ID:-manual}
else
  "$PY" -u results/2026-11_proposition_check/prop_check.py --out results/2026-11_proposition_check
fi
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
