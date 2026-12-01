#!/bin/bash
#SBATCH --job-name=QIDP_unit
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_interpretability_disjoint_pool/logs/%x_%j.log
# Straggler recovery on mit_quicktest (pass --export=ALL,TASKS=t1,t2).
mkdir -p /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_interpretability_disjoint_pool/logs
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID tasks=${TASKS:-none} host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -B -u results/2026-11_interpretability_disjoint_pool/idp_run.py --tasks "$TASKS" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
