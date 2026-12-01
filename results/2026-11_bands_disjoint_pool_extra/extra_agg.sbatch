#!/bin/bash
#SBATCH --job-name=QEX_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_extra/logs/%x_%j.log
# Aggregate production part files in parts/ (never smoke/) into summary tables and decision.json.
# No git commands in this job.
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_extra/extra_agg.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX="/tmp/qextra_pyc_${SLURM_JOB_ID:-$$}"
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_bands_disjoint_pool_extra/extra_aggregate.py ${AGG_ARGS:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
