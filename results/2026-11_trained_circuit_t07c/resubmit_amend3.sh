#!/bin/bash
# T07c reruns of RUNBOOK amendment 3 (12 Nov 2026): the four unfinished stage-1 tasks at q = 12, the selection,
# the stage-2 runs at q = 4, 8 and 12 that job 28733984 never wrote, and the reading. CPU only, names QT7C_*.
# Finished tasks are skipped and a training continues from its checkpoint, so this can be run again as it is.
set -e -o pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07c
L=/orcd/pool/005/sebasmos/qml_t07c_private/logs; mkdir -p $L
X=node1700,node1801,node1411
sb() { sbatch --parsable --exclude=$X "$@" | cut -d';' -f1; }
pack() { sb --job-name=$1 --time=$2 --export=ALL,STAGE=$3,TASKFILE=$4,FIRST=$5,LAST=$6 ${7:+--dependency=$7} t07c_pack.sbatch; }
S1=$(pack QT7C_s1s 01:30:00 stage1 tasks_stage1_small.tsv 33 36)
SEL=$(sb --job-name=QT7C_sel --dependency=afterany:$S1 --export=ALL,WHAT=stage1 t07c_post.sbatch)
S2=$(pack QT7C_s2s 02:00:00 stage2 tasks_stage2_small.tsv 1 20)
S2=$S2:$(pack QT7C_s2s 02:00:00 stage2 tasks_stage2_small.tsv 21 40)
for a in 41 45 49 53 57; do S2=$S2:$(pack QT7C_s2s 03:00:00 stage2 tasks_stage2_small.tsv $a $((a + 3)) afterany:$SEL); done
AGG=$(sb --job-name=QT7C_agg --dependency=afterany:$S2 --export=ALL,WHAT=stage2 t07c_post.sbatch)
echo "$(date) amendment3 stage1=$S1 select=$SEL stage2=$S2 agg=$AGG" | tee -a $L/jobids.txt
