#!/bin/bash
#SBATCH --job-name=QPC_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_proposition_classifier/logs/%x_%j.log
# Aggregation of the part files into the tables, the decision file and the README. No git in this job.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date)"
"$PY" -u results/2026-11_proposition_classifier/pc_aggregate.py ${AGG_ARGS:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
