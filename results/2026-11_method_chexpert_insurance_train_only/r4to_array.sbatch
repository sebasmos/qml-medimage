#!/bin/bash
#SBATCH --job-name=QR4_to
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --array=0-3
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_chexpert_insurance_train_only/logs/%x_%A_%a.out
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
MODELS=(medsiglip rad-dino xraysiglip vit-b32-timm)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
echo "task=$SLURM_ARRAY_TASK_ID model=$MODEL job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u results/2026-11_method_chexpert_insurance_train_only/r4to_run.py --model "$MODEL" --seeds 0-9 --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
