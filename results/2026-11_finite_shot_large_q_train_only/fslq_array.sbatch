#!/bin/bash
#SBATCH --job-name=QFSLQ_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-19
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_large_q_train_only/logs/%x_%A_%a.log
# Production array (20 tasks, 100 units total): j = 10 * encoder + seed, running cells 6..10.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_finite_shot_large_q_train_only/fslq_array.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p results/2026-11_finite_shot_large_q_train_only/logs results/2026-11_finite_shot_large_q_train_only/parts
J=$SLURM_ARRAY_TASK_ID
E=$((J / 10)); S=$((J % 10))
LIST=${TASKS:-$(for c in 6 7 8 9 10; do echo $((110 * E + 10 * c + S)); done)}
echo "array_task=$J job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) tasks=$(echo $LIST)"
FAIL=0
for T in $LIST; do
  "$PY" -u results/2026-11_finite_shot_large_q_train_only/fslq_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" || { echo "task $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
