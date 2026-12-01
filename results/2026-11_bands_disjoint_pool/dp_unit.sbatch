#!/bin/bash
#SBATCH --job-name=QDP_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool/logs/%x_%j.log
# Straggler runner on mit_quicktest (15 min, non-preemptable). Pass TASKS="12 13".
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" --export=ALL,TASKS="12" results/2026-11_bands_disjoint_pool/dp_unit.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
[ -n "${TASKS:-}" ] || { echo "TASKS is empty"; exit 2; }
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) tasks=$TASKS"
FAIL=0
for T in $TASKS; do
  "$PY" -u results/2026-11_bands_disjoint_pool/dp_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" || { echo "task $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
