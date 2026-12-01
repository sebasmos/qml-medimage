#!/bin/bash
#SBATCH --job-name=QFV_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --array=0-23
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime/logs/%x_%A_%a.out
# X15 favourable regime: one task = one (seed set, feature map): both encoders, all five q, ten seeds; see RUNBOOK.md.
# Index 0-11 = seeds 0 to 9 (primary), 12-23 = seeds 10 to 19 (replication). Finished (cell, seed) files are skipped.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fv_run.py --index "$SLURM_ARRAY_TASK_ID" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
