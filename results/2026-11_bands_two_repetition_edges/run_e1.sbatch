#!/bin/bash
# Edge run, insurance cells. The 300 (encoder, q, seed) items are split into 60 fixed worker shares (item index % 60:
# one encoder and seed at the five qubit counts), both preprocessing arms, largest q first. Array task T of 15 runs four
# shares in two streams side by side, 8 CPUs each: T then T + 30, and T + 15 then T + 45. Resumable per unit.
# LIMIT (seconds of wall clock per fit) is required; ROUND and CS name a later round with further values of C.
#   sbatch --export=ALL,LIMIT=<seconds> results/2026-11_bands_two_repetition_edges/run_e1.sbatch
#   sbatch --export=ALL,LIMIT=<seconds>,ROUND=r2,CS=100000.0 results/2026-11_bands_two_repetition_edges/run_e1.sbatch
#SBATCH --job-name=QFL_e1
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1386,node1605,node1928,node2613,node2621,node2627,node2633,node2635,node1320,node1404,node1312,node1702,node1632,node2805,node3207,node2003,node2010,node2501
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=72G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-14
#SBATCH --output=/orcd/pool/005/sebasmos/qfl_two_rep/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/qfl_pyc_${SLURM_JOB_ID}
export QFL_TMP=/tmp/qfl_tmp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$QFL_TMP"; trap 'rm -rf "$QFL_TMP"' EXIT; trap 'rm -rf "$QFL_TMP"; exit 143' TERM
export SLURM_CPUS_PER_TASK=8          # streams side by side, 8 threads each
L=/orcd/pool/005/sebasmos/qfl_two_rep/logs
RUN=results/2026-11_bands_two_repetition_edges/run.py
T=$SLURM_ARRAY_TASK_ID
[ -n "$LIMIT" ] || { echo "LIMIT is not set"; exit 1; }
EXTRA="--round ${ROUND:-r1}"; [ -n "$CS" ] && EXTRA="$EXTRA --cs $CS"
echo "task=$T host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) limit=$LIMIT $EXTRA"
( for W in $T $((T + 30)); do $PY -u $RUN worker --index $W --of 60 --limit $LIMIT --n_jobs 8 $EXTRA || exit 1; done ) >> $L/QFL_e1_${SLURM_ARRAY_JOB_ID}_${T}_a.log 2>&1 &
P1=$!
( for W in $((T + 15)) $((T + 45)); do $PY -u $RUN worker --index $W --of 60 --limit $LIMIT --n_jobs 8 $EXTRA || exit 1; done ) >> $L/QFL_e1_${SLURM_ARRAY_JOB_ID}_${T}_b.log 2>&1 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?
echo "exit=$R1,$R2 end=$(date)"
[ $R1 -eq 0 ] && [ $R2 -eq 0 ]
