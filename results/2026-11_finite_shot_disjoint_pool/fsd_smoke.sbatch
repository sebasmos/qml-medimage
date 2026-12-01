#!/bin/bash
#SBATCH --job-name=QFSD_smk
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_disjoint_pool/logs/%x_%j.log
# Smoke run on mit_quicktest: rad-dino q=4 subset 0 (task 0) and rad-dino q=64 b1 subset 0 (task 72) with --smoke.
# Writes to smoke/ only (never read by fsd_aggregate.py).
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p results/2026-11_finite_shot_disjoint_pool/logs results/2026-11_finite_shot_disjoint_pool/smoke
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
FAIL=0
for T in 0 72; do
  "$PY" -u results/2026-11_finite_shot_disjoint_pool/fsd_run.py --task "$T" --smoke --n_jobs "$SLURM_CPUS_PER_TASK" || FAIL=1
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
