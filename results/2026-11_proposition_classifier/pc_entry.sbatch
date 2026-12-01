#!/bin/bash
#SBATCH --job-name=QPC_entry
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_proposition_classifier/logs/%x_%j.log
# Amendment 2: entry-level summaries with exact differences, CPU only. INDEX = one or several of 0 to 32
# (index = 11 * encoder + q_index), seeds 0 to 9 one after the other; a finished unit is skipped.
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" --export=ALL,INDEX="0 1 2" results/2026-11_proposition_classifier/pc_entry.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
[ -n "${INDEX:-}" ] || { echo "INDEX is empty"; exit 2; }
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) index=$INDEX seeds=${SEEDS:-0-9}"
FAIL=0
for I in $INDEX; do
  "$PY" -u results/2026-11_proposition_classifier/pc_entry.py --index "$I" --seeds "${SEEDS:-0-9}" --workers "$SLURM_CPUS_PER_TASK" \
    --out results/2026-11_proposition_classifier/entry || { echo "index $I FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
