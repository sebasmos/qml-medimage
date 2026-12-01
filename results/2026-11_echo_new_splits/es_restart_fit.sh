#!/bin/bash
# es_restart_fit.sh -- results/2026-11_echo_new_splits: restart one fit task that sits on a node without starting
# (RUNBOOK.md, "How failures are handled").  Run on a login node.
#   bash es_restart_fit.sh <seed> <fits array job id> <array index> <worker job id>
# It acts only if the task is RUNNING, its job name starts with QSEC_es_fit_ and its log file does not exist
# (the batch script never started).  The task is cancelled by its job id, the same command is submitted again
# for that index with the node added to the excluded nodes, and the final-fit job of the split is made to wait
# for the new task as well.  Every step is appended to jobs_submitted.txt.
set -euo pipefail
S=$1; A=$2; I=$3; W=$4
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_echo_new_splits
BASE=/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits
NAME=$(squeue -h -j ${A}_${I} -o "%j" | head -1); STATE=$(squeue -h -j ${A}_${I} -o "%T" | head -1); NODE=$(squeue -h -j ${A}_${I} -o "%N" | head -1)
RUNT=$(squeue -h -j ${A}_${I} -o "%M" | head -1)
LOG=$BASE/logs/QSEC_es_fit_${S}_${A}_${I}.out
case "$NAME" in QSEC_es_fit_$S) ;; *) echo "job ${A}_${I} has name [$NAME], not QSEC_es_fit_$S: nothing done"; exit 1;; esac
[ "$STATE" = RUNNING ] || { echo "job ${A}_${I} is $STATE, not RUNNING: nothing done"; exit 1; }
[ ! -e "$LOG" ] || { echo "log file exists ($LOG): the task has started, nothing done"; exit 1; }
scancel ${A}_${I}
EXC=$(grep -m1 '^#SBATCH --exclude=' es_job.sbatch | sed 's/^#SBATCH --exclude=//'),$NODE
N=$(sbatch --parsable --job-name=QSEC_es_fit_$S --partition=mit_normal,mit_preemptable --array=$I --exclude=$EXC --output=$BASE/logs/%x_%A_%a.out --export=ALL,ES_SPLIT=$S es_job.sbatch fits)
DEP=$(scontrol show job $W | tr ' ' '\n' | grep '^Dependency=' | sed 's/^Dependency=//; s/([a-z]*)//g; s/_\*//g')
if [ -z "$DEP" ] || [ "$DEP" = "(null)" ]; then NEWDEP="afterany:${N}_${I}"; else NEWDEP="$DEP,afterany:${N}_${I}"; fi
scontrol update JobId=$W Dependency="$NEWDEP"
echo "$(date '+%F %T') split $S: fit task ${A}_${I} ran $RUNT on $NODE without a log file, cancelled by job id; submitted again as ${N}_${I} with $NODE excluded; worker $W now waits for: $NEWDEP" | tee -a jobs_submitted.txt
