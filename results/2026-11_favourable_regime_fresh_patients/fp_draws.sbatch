#!/bin/bash
#SBATCH --job-name=QFX_fp_draws
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/fresh_patients/logs/%x_%j.out
# Step 0, before the runbook is fixed: patients of the pool outside all 20 stored subsets, the number of patient-disjoint
# draws that fit, and the draws (row numbers, outside git). Counts only go to the results folder.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_fresh_patients || exit 1
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}
echo "host=$(hostname) start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fp_draws.py --out_counts fresh_pool_counts.json --out_draws /orcd/pool/005/sebasmos/qfx_controls/fresh_patients/draws.npz
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
