#!/bin/bash
#SBATCH --job-name=QE2_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-39
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid2/logs/%x_%A_%a.out
# Extended C grid and raised iteration cap for bsp_r2, post hoc: one task = one (seed, encoder), the five q (5 units); see
# RUNBOOK.md. Index = 2 x seed + encoder (0 MedSigLIP, 1 RAD-DINO). Finished units are skipped.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid2 || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 WG2_VERBOSE=1
export PYTHONPYCACHEPREFIX=/tmp/qe2_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, see RUNBOOK amendment 1
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u wg2_run.py --index "$SLURM_ARRAY_TASK_ID" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
