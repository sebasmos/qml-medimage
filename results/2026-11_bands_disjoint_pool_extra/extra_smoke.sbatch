#!/bin/bash
#SBATCH --job-name=QEX_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_disjoint_pool_extra/logs/%x_%j.log
# Smoke run on mit_quicktest: partition overlap check, noCX verification, and rad-dino subset 0 at q in {4, 16} (train_only).
# Writes to smoke/ only (never read by extra_aggregate.py).
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_bands_disjoint_pool_extra/extra_smoke.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX="/tmp/qextra_pyc_${SLURM_JOB_ID:-$$}"
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_bands_disjoint_pool_extra/extra_run.py --smoke --n_jobs "$SLURM_CPUS_PER_TASK" ${EXTRA_ARGS:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
