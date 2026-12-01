#!/bin/bash
#SBATCH --job-name=QFSD_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-35
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_disjoint_pool/logs/%x_%A_%a.log
# Production array (36 tasks, 216 units total) for 18 patient-disjoint subsets.
# Task j runs units T with T mod 36 == j (6 units/task). Resumable on --requeue.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_finite_shot_disjoint_pool/fsd_array.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
STRIDE=36
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p results/2026-11_finite_shot_disjoint_pool/logs results/2026-11_finite_shot_disjoint_pool/parts
LIST=${TASKS:-$(seq "$SLURM_ARRAY_TASK_ID" $STRIDE 215)}
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) units=$(echo $LIST)"
FAIL=0
for T in $LIST; do
  "$PY" -u results/2026-11_finite_shot_disjoint_pool/fsd_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" || { echo "unit $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
