#!/bin/bash
# Submits the whole T07c chain (CPU only, 12 jobs, names QT7C_*). Run once from this folder AFTER the RUNBOOK is pushed and the smoke test passed.
#   bash submit_all.sh            stage 1 -> selection -> stage 2 -> reading
# Packed jobs (16 cores, 4 tasks at a time, 4 threads each) because the account sits at its job submit limit (RUNBOOK amendment 2).
set -e -o pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07c
L=/orcd/pool/005/sebasmos/qml_t07c_private/logs; mkdir -p $L
sb() { sbatch --parsable "$@" | cut -d';' -f1; }
pack() { sb --job-name=$1 --time=$2 --export=ALL,STAGE=$3,TASKFILE=$4,FIRST=$5,LAST=$6 ${7:+--dependency=$7} t07c_pack.sbatch; }
S1=$(pack QT7C_s1s 01:30:00 stage1 tasks_stage1_small.tsv 1 36)
for a in 1 5 9; do S1=$S1:$(pack QT7C_s1L 04:00:00 stage1 tasks_stage1_q64.tsv $a $((a + 3))); done
SEL=$(sb --job-name=QT7C_sel --dependency=afterany:$S1 --export=ALL,WHAT=stage1 t07c_post.sbatch)
S2=$(pack QT7C_s2s 03:00:00 stage2 tasks_stage2_small.tsv 1 60 afterany:$SEL)
for a in 1 5 9 13 17; do S2=$S2:$(pack QT7C_s2L 06:00:00 stage2 tasks_stage2_q64.tsv $a $((a + 3)) afterany:$SEL); done
AGG=$(sb --job-name=QT7C_agg --dependency=afterany:$S2 --export=ALL,WHAT=stage2 t07c_post.sbatch)
echo "$(date) stage1=$S1 select=$SEL stage2=$S2 agg=$AGG" | tee -a $L/jobids.txt
