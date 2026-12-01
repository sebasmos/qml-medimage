#!/bin/bash
#SBATCH --job-name=QFSLQD_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_large_q_disjoint_pool/logs/%x_%j.log
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) units=${UNITS:-none}"
FAIL=0
for U in ${UNITS:?UNITS env var required}; do
  "$PY" -u results/2026-11_finite_shot_large_q_disjoint_pool/fslqd_run.py --unit "$U" --n_jobs "$SLURM_CPUS_PER_TASK" || FAIL=1
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
