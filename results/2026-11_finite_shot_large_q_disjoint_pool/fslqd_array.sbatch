#!/bin/bash
#SBATCH --job-name=QFSLQD_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-35
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_large_q_disjoint_pool/logs/%x_%A_%a.log
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
STRIDE=36
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p results/2026-11_finite_shot_large_q_disjoint_pool/logs results/2026-11_finite_shot_large_q_disjoint_pool/parts
LIST=${UNITS:-$(seq "$SLURM_ARRAY_TASK_ID" $STRIDE 179)}
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) units=$(echo $LIST)"
FAIL=0
for U in $LIST; do
  "$PY" -u results/2026-11_finite_shot_large_q_disjoint_pool/fslqd_run.py --unit "$U" --n_jobs "$SLURM_CPUS_PER_TASK" || { echo "unit $U FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
