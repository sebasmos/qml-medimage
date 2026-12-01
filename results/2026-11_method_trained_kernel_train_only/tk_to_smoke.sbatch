#!/bin/bash
#SBATCH --job-name=QTK_smk
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_trained_kernel_train_only/logs/%x_%j.out
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_trained_kernel_train_only || exit 1
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
mkdir -p smoke
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -u tk_to_run.py --model rad-dino --q 4 --seeds 0-0 --out smoke --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
