#!/bin/bash
#SBATCH --job-name=QSDP_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_scale_disjoint_pool/logs/%x_%j.log
# Straggler runner on mit_quicktest (15 min, non-preemptable). Pass TASKS="22 23" or CHECK_ONLY=1.
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" --export=ALL,TASKS="22" results/2026-11_scale_disjoint_pool/scale_dp_unit.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) tasks=${TASKS:-} check_only=${CHECK_ONLY:-0}"
FAIL=0
if [ "${CHECK_ONLY:-0}" = "1" ]; then
  "$PY" -u results/2026-11_scale_disjoint_pool/scale_dp_run.py --check-partition || FAIL=1
fi
for T in ${TASKS:-}; do
  "$PY" -u results/2026-11_scale_disjoint_pool/scale_dp_run.py --task "$T" --workers "$SLURM_CPUS_PER_TASK" || { echo "task $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
