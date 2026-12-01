#!/bin/bash
#SBATCH --job-name=QG2C_to
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-17
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_chexpert_labels_train_only/logs/%x_%A_%a.out
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
MODELS=(medsiglip-448-v2 rad-dino xraysiglip)
QS=(4 8 16)
T=$SLURM_ARRAY_TASK_ID
MODEL=${MODELS[$((T / 6))]}
Q=${QS[$(((T / 2) % 3))]}
GRP=$((T % 2))
echo "task=$T model=$MODEL q=$Q group=$GRP job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u results/2026-11_method_chexpert_labels_train_only/g2to_run.py compute --model "$MODEL" --q "$Q" --group "$GRP" --seeds 0-9 --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
