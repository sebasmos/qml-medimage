#!/bin/bash
#SBATCH --job-name=QCM_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --array=0-39
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators/logs/%x_%A_%a.out
# Comparators for the lead of bsp_r2 on engineered labels, post hoc: one task = one (seed, encoder), the five q (5 units);
# see RUNBOOK.md. Index = 2 x seed + encoder (0 MedSigLIP, 1 RAD-DINO). Finished units are skipped.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 CMP_VERBOSE=1
export PYTHONPYCACHEPREFIX=/tmp/qcm_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u cmp_run.py --index "$SLURM_ARRAY_TASK_ID" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
