#!/bin/bash
#SBATCH --job-name=QI55_ce
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --array=0-1
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_issues_55_56_57_exact_train_only/logs/%x_%A_%a.out
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_issues_55_56_57_exact_train_only || exit 1
: "${EXPORT_COMMIT:?EXPORT_COMMIT must be set}"
echo "slice=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) export_commit=$EXPORT_COMMIT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -u i55_57_to_clean_export.py --slice "$SLURM_ARRAY_TASK_ID" --commit "$EXPORT_COMMIT" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
