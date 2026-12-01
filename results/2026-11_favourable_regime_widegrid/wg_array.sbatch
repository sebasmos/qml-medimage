#!/bin/bash
#SBATCH --job-name=QFW_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-49
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid/logs/%x_%A_%a.out
# Widened grids, post hoc: one task = one (feature map, pair of seeds): both encoders, the five q (20 units); see RUNBOOK.md
# (amendment 1). Index = 10 x map + seed pair, maps in the order bsp_r2, bsp_r3, zz_r2_b0.5, zz_r1_b0.5, proj_bsp. Finished units are skipped.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u wg_run.py --index "$SLURM_ARRAY_TASK_ID" --seeds_per_task 2 --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
