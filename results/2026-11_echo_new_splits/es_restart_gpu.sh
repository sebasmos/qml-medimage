#!/bin/bash
# es_restart_gpu.sh -- results/2026-11_echo_new_splits: restart a Gram-matrix job or a final-fit job that sits on a
# node without starting (RUNBOOK.md, "How failures are handled").  Run on a login node.
#   bash es_restart_gpu.sh kernels <seed> <job id>     or     bash es_restart_gpu.sh worker <seed> <job id>
# It acts only if the job is RUNNING, has the expected name (QSEC_es_k_<seed> or QSEC_es_w_<seed>) and its log file
# does not exist (the batch script never started).  The same command is submitted again with the node excluded and
# with the dependencies the old job still had, every pending job of this run that waited for the old job id (afterok
# or afterany) is made to wait for the new one instead, and the old job is cancelled by its job id.
# Every step is appended to jobs_submitted.txt.
set -euo pipefail
KIND=$1; S=$2; OLD=$3
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_echo_new_splits
BASE=/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits
case "$KIND" in kernels) NAME=QSEC_es_k_$S; TL=00:40:00;; worker) NAME=QSEC_es_w_$S; TL=01:30:00;; *) echo "kernels or worker"; exit 2;; esac
GPU="--partition=mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 --cpus-per-task=16 --mem=64G"
HAVE=$(squeue -h -j $OLD -o "%j" | head -1); STATE=$(squeue -h -j $OLD -o "%T" | head -1); NODE=$(squeue -h -j $OLD -o "%N" | head -1); RUNT=$(squeue -h -j $OLD -o "%M" | head -1)
[ "$HAVE" = "$NAME" ] || { echo "job $OLD has name [$HAVE], not $NAME: nothing done"; exit 1; }
[ "$STATE" = RUNNING ] || { echo "job $OLD is $STATE, not RUNNING: nothing done"; exit 1; }
[ ! -e "$BASE/logs/${NAME}_${OLD}.out" ] || { echo "log file exists: the job has started, nothing done"; exit 1; }
OLDDEP=$(scontrol show job $OLD | tr ' ' '\n' | grep '^Dependency=' | sed 's/^Dependency=//; s/([a-z]*)//g; s/_\*//g')
# order: new job first, then the waiting jobs are pointed at it, then the old job is cancelled (a job that waits
# with afterok for a cancelled job could otherwise be dropped by the scheduler)
EXC=$(grep -m1 '^#SBATCH --exclude=' es_job.sbatch | sed 's/^#SBATCH --exclude=//'),$NODE
D=""; if [ -n "$OLDDEP" ] && [ "$OLDDEP" != "(null)" ]; then D="--dependency=$OLDDEP"; fi
N=$(sbatch --parsable --job-name=$NAME $GPU --time=$TL --exclude=$EXC $D --export=ALL,ES_SPLIT=$S es_job.sbatch $KIND)
MSG="$(date '+%F %T') split $S: $KIND job $OLD ran $RUNT on $NODE without a log file, cancelled by job id; submitted again as $N with $NODE excluded"
for id in $(squeue -u "$USER" -h -t PD -o "%A %j" | awk '$2 ~ /^QSEC_es_/ {print $1}' | sort -u); do
  [ "$id" = "$N" ] && continue
  dep=$(scontrol show job $id 2>/dev/null | tr ' ' '\n' | grep '^Dependency=' | head -1 | sed 's/^Dependency=//; s/([a-z]*)//g; s/_\*//g')
  case ",$dep," in
    *":$OLD,"*) new=$(echo "$dep" | sed "s/:$OLD\b/:$N/g"); scontrol update JobId=$id Dependency="$new"; MSG="$MSG; job $id now waits for $new";;
  esac
done
scancel $OLD
echo "$MSG" | tee -a jobs_submitted.txt
