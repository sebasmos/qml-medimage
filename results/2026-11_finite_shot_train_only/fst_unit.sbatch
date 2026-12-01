#!/bin/bash
#SBATCH --job-name=QFT_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_train_only/logs/%x_%j.log
# A given list of units on the quick queue (15 minutes, not preemptable): smoke runs and stragglers.
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" --export=ALL,TASKS="0 40",EXTRA=--smoke results/2026-11_finite_shot_train_only/fst_unit.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
[ -n "${TASKS:-}" ] || { echo "TASKS is empty"; exit 2; }
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) units=$(echo $TASKS)"
FAIL=0
for T in $TASKS; do
  "$PY" -u results/2026-11_finite_shot_train_only/fst_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" ${EXTRA:-} || { echo "unit $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
