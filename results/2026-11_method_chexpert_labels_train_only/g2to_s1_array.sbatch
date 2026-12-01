#!/bin/bash
#SBATCH --job-name=QG2S_to
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-2
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_chexpert_labels_train_only/logs/%x_%A_%a.out
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
LABELS_FILE="results/2026-11_method_chexpert_labels_train_only/s1_labels.txt"
if [ ! -f "$LABELS_FILE" ]; then
  echo "ERROR: missing $LABELS_FILE" >&2
  exit 2
fi
LABEL=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LABELS_FILE")
if [ -z "$LABEL" ]; then
  echo "no label for task $SLURM_ARRAY_TASK_ID"
  exit 0
fi
echo "task=$SLURM_ARRAY_TASK_ID label=$LABEL job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u results/2026-11_method_chexpert_labels_train_only/g2to_run.py s1 --label "$LABEL" --q 8 --seeds 0-4 --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
