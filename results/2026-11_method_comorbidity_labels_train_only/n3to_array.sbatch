#!/bin/bash
#SBATCH --job-name=QN3_to
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-17
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_comorbidity_labels_train_only/logs/%x_%A_%a.out
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
MODELS=(medsiglip-448-v2 rad-dino xraysiglip)
QS=(4 8 16)
T=$SLURM_ARRAY_TASK_ID
NULL_FLAG=""
if [ "$T" -ge 9 ]; then
  NULL_FLAG="--null"
  T=$((T - 9))
fi
MODEL=${MODELS[$((T / 3))]}
Q=${QS[$((T % 3))]}
echo "task=$SLURM_ARRAY_TASK_ID model=$MODEL q=$Q null=$NULL_FLAG job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u results/2026-11_method_comorbidity_labels_train_only/n3to_run.py compute $NULL_FLAG --model "$MODEL" --q "$Q" --seeds 0-9 --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
