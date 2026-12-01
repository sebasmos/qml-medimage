#!/bin/bash
#SBATCH --job-name=QFSLQ_smk
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_large_q_train_only/logs/%x_%j.log
# Smoke run on mit_quicktest: rad-dino q=96 seed 0 (task 60) and medsiglip-v2 q=96 seed 0 (task 170) with --smoke.
# Writes to smoke/ only (never read by fslq_aggregate.py).
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p results/2026-11_finite_shot_large_q_train_only/logs results/2026-11_finite_shot_large_q_train_only/smoke
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
FAIL=0
for T in 60 170; do
  "$PY" -u results/2026-11_finite_shot_large_q_train_only/fslq_run.py --task "$T" --smoke --n_jobs "$SLURM_CPUS_PER_TASK" || FAIL=1
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
