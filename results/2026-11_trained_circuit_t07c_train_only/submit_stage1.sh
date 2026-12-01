#!/bin/bash
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07c_train_only
L=$REPO/work/t07c_to_private/logs
mkdir -p "$L"
cd "$D"
EXCL=$(tr '\n' ',' < "$REPO/work/qrp_candidates/exclude_nodes.txt" | tr ',' '\n' | sed '/^$/d' | sort -u | paste -sd,)
NQ=$(squeue -u sebasmos -h | wc -l)
echo "Current squeue count: $NQ"
sb() { sbatch --parsable --exclude="$EXCL" "$@" | cut -d';' -f1; }
pack() { sb --job-name="$1" --time="$2" --cpus-per-task="$3" --export=ALL,STAGE=stage1,TASKFILE="$4",FIRST="$5",LAST="$6",NPAR="$7",THREADS="$8" t07c_to_pack.sbatch; }

J1=$(pack QTC_s1_48 01:00:00 16 tasks_stage1_small.tsv 1 24 4 4)
J2=$(pack QTC_s1_12a 02:00:00 16 tasks_stage1_small.tsv 25 28 4 4)
J3=$(pack QTC_s1_12b 02:00:00 16 tasks_stage1_small.tsv 29 32 4 4)
J4=$(pack QTC_s1_12c 02:00:00 16 tasks_stage1_small.tsv 33 36 4 4)
J5=$(pack QTC_s1_64a 04:30:00 16 tasks_stage1_q64.tsv 1 4 4 4)
J6=$(pack QTC_s1_64b 04:30:00 16 tasks_stage1_q64.tsv 5 8 4 4)
J7=$(pack QTC_s1_64c 04:30:00 16 tasks_stage1_q64.tsv 9 12 4 4)
S1="$J1:$J2:$J3:$J4:$J5:$J6:$J7"
SEL=$(sb --job-name=QTC_sel --dependency="afterany:$S1" --export=ALL,WHAT=stage1 t07c_to_post.sbatch)
echo "$(date) stage1=$S1 select=$SEL" | tee -a jobs_submitted.txt "$L/jobids.txt"
