#!/bin/bash
# Smoke test: one small cell with one seed of each seed set and both preprocessing arms, the largest q with one seed,
# a resume pass; output outside the production folders.
# Submit from the clone root:  sbatch results/2026-11_bands_tuned_quantum_widegrid/smoke.sbatch
#SBATCH --job-name=QE6_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qe6_bands_widegrid/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX=/tmp/qe6_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, see RUNBOOK amendment 2
export QE6_WORK=/orcd/pool/005/sebasmos/qe6_bands_widegrid/smoke QE6_STORE=/orcd/pool/005/sebasmos/data_private/bands_tunedq_wide_smoke
RUN=results/2026-11_bands_tuned_quantum_widegrid/run.py
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
$PY -u $RUN cell --model rad-dino --q 4 --seeds 0,10 --n_jobs 8 || RC=1
$PY -u $RUN cell --model medsiglip-v2 --q 16 --seeds 0 --preps train_only --n_jobs 8 || RC=1
$PY -u $RUN cell --model rad-dino --q 4 --seeds 0,10 --n_jobs 8 || RC=1
echo "exit=$RC end=$(date)"
exit $RC
