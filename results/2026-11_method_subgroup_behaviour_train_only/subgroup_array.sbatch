#!/bin/bash
#SBATCH --job-name=Q10D_sub
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_subgroup_behaviour_train_only/logs/%x_%A_%a.out
set -e
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_subgroup_behaviour_train_only
echo "task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -u subgroup_run.py   --cell-index "$SLURM_ARRAY_TASK_ID"   --seeds "${SEEDS:-0-9}"   --n_jobs "${SLURM_CPUS_PER_TASK:-8}"   --out "${OUT_DIR:-parts}"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
