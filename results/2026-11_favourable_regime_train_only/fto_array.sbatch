#!/bin/bash
#SBATCH --job-name=QFTO_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-19
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_train_only/logs/%x_%A_%a.out
# One task = one seed: both encoders, the five q (10 units). Finished units are skipped. See RUNBOOK.md.
# Submit with the bad nodes excluded: sbatch --exclude="$(tr -d '\n' < ../../work/qrp_candidates/exclude_nodes.txt)" fto_array.sbatch
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_train_only || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u fto_run.py --seed "$SLURM_ARRAY_TASK_ID" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
