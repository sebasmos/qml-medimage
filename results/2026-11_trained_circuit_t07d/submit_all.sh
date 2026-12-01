#!/bin/bash
# Submits T07d (CPU only, job names QE3_*). Run once from this folder AFTER the RUNBOOK is pushed and the smoke test passed.
#   bash submit_all.sh            every job
#   bash submit_all.sh rest       every job but QE3_As (used on 14 Nov 2026, when QE3_As had been accepted and the rest refused; RUNBOOK amendment 2)
# Packed jobs, because the account sits at its job submit limit (RUNBOOK amendment 2): 9 jobs in place of 63.
# Stage A and stage B do not depend on each other and start together; the aggregation is submitted with afterany on all of them.
set -e -o pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07d
L=/orcd/pool/005/sebasmos/qml_t07d_private/logs; mkdir -p $L
J=""
sb() { local id; id=$(sbatch --parsable "$@" | cut -d';' -f1); J=${J:+$J:}$id; echo "$(date) $id $*" >> $L/jobids.txt; echo "submitted $id"; }
# stage A: q = 4, 8, 12 (60 runs, 4 at a time); q = 64 (20 runs, 10 at a time, 3 worker processes each)
[ "$1" = rest ] || sb --job-name=QE3_As --time=04:00:00 --cpus-per-task=16 --mem=64G --export=ALL,STAGE=A,TASKFILE=tasks_small.tsv,FIRST=1,LAST=60,THREADS=4 t07d_job.sbatch
sb --job-name=QE3_AL --time=04:00:00 --cpus-per-task=40 --mem=120G --export=ALL,STAGE=A,TASKFILE=tasks_q64.tsv,FIRST=1,LAST=20,NPAR=10,PAR=3,THREADS=1 t07d_job.sbatch
# stage B: q = 4 and 8 (40 runs, 4 at a time); q = 12 (2 jobs of 10 runs, the two kernel types of a run side by side); q = 64 (4 jobs of 5 runs, fidelity with 3 worker processes beside the projected training)
sb --job-name=QE3_Bs --time=03:00:00 --cpus-per-task=16 --mem=64G --export=ALL,STAGE=B,TASKFILE=tasks_small.tsv,FIRST=1,LAST=40,THREADS=4 t07d_job.sbatch
for a in 41 51; do sb --job-name=QE3_Bm --time=06:00:00 --cpus-per-task=40 --mem=100G --export=ALL,STAGE=B,TASKFILE=tasks_small.tsv,FIRST=$a,LAST=$((a + 9)),NPAR=10,SPLIT=1,THREADS=2 t07d_job.sbatch; done
for a in 1 6 11 16; do sb --job-name=QE3_BL --time=10:00:00 --cpus-per-task=24 --mem=64G --export=ALL,STAGE=B,TASKFILE=tasks_q64.tsv,FIRST=$a,LAST=$((a + 4)),NPAR=5,SPLIT=1,PAR=3,THREADS=1 t07d_job.sbatch; done
[ -n "$EXTRA_DEP" ] && J=$J:$EXTRA_DEP
sb --dependency=afterany:$J t07d_post.sbatch
echo "$(date) all=$J" | tee -a $L/jobids.txt
