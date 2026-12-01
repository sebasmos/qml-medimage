#!/bin/bash
#SBATCH --job-name=QBP_bands
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --array=0-63%16
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_pool/logs/%x_%A_%a.out
# X8 production: 64 CPU tasks (encoder x q x preprocessing x block of 5 draws). No GPU. Resumable: finished draws are skipped.
# submit from the clone: sbatch results/2026-11_bands_pool/x8_array.sbatch
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_pool
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u x8_run.py task --index "$SLURM_ARRAY_TASK_ID"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
