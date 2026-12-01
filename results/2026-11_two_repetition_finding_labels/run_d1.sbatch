#!/bin/bash
# Finding-label array. The 240 (label, encoder, seed) items are split into 80 fixed worker shares (item index % 80);
# an item is the five cell units (q = 4, 6, 8, 11, 16) with their PCA candidates and the full-embedding unit.
# Array task T of 20 runs four worker shares in two streams side by side, 8 CPUs each: T then T + 40, and T + 20
# then T + 60 (RUNBOOK amendment 2: the account allows 256 submitted jobs per user, shared with other experiments).
# Resumable per unit. Submit from the clone root:
#   sbatch results/2026-11_two_repetition_finding_labels/run_d1.sbatch
#SBATCH --job-name=QFL_d1
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --array=0-19
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export SLURM_CPUS_PER_TASK=8          # two streams side by side, 8 threads each
RUN=results/2026-11_two_repetition_finding_labels/run.py
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
T=$SLURM_ARRAY_TASK_ID
echo "task=$T host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
( for W in $T $((T + 40)); do $PY -u $RUN worker --index $W --of 80 --n_jobs 8 || exit 1; done ) >> $L/QFL_d1_${SLURM_ARRAY_JOB_ID}_${T}_a.log 2>&1 &
P1=$!
( for W in $((T + 20)) $((T + 60)); do $PY -u $RUN worker --index $W --of 80 --n_jobs 8 || exit 1; done ) >> $L/QFL_d1_${SLURM_ARRAY_JOB_ID}_${T}_b.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "exit=$R1,$R2 end=$(date)"
[ $R1 -eq 0 ] && [ $R2 -eq 0 ]
