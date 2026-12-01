#!/bin/bash
# Smoke test of the wide-grid refit of the two-repetition band cells (RUNBOOK section 6): stored units refitted
# through this folder's run.py, both preprocessing arms, one unit at q = 16 (transductive arm only, side by side),
# a resume pass, and the comparison of the stored-grid rows with the stored per-unit rows (smoke_check.csv).
# Output in separate smoke folders. Submit from the clone root:
#   sbatch results/2026-11_bands_two_repetition_widegrid/smoke.sbatch
#SBATCH --job-name=QFL_d2_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export QFL_D2_ROOT=/orcd/pool/005/sebasmos/qfl_two_rep/d2_smoke
export SLURM_CPUS_PER_TASK=8          # two processes side by side, 8 threads each
RUN=results/2026-11_bands_two_repetition_widegrid/run.py
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
$PY -u $RUN cell --model medsiglip-v2 --q 16 --seeds 0 --preps transductive --n_jobs 8 > $L/QFL_d2_smoke_${SLURM_JOB_ID}_q16.log 2>&1 &
P1=$!
$PY -u $RUN cell --model rad-dino --q 4 --seeds 0,10 --n_jobs 8 || RC=1
$PY -u $RUN cell --model vit-b32-timm --q 6 --seeds 1 --n_jobs 8 || RC=1
$PY -u $RUN cell --model medsiglip-v2 --q 11 --seeds 15 --n_jobs 8 || RC=1
$PY -u $RUN cell --model rad-dino --q 4 --seeds 0,10 --n_jobs 8 || RC=1
wait $P1 || RC=1
echo "== q16 log"; cat $L/QFL_d2_smoke_${SLURM_JOB_ID}_q16.log
$PY -u $RUN smoke_compare || RC=1
echo "exit=$RC end=$(date)"
exit $RC
