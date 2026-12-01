#!/bin/bash
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07c_train_only
L=$REPO/work/t07c_to_private/logs
mkdir -p "$L"
cd "$D"
DEP=${1:-}
EXCL=$(tr '\n' ',' < "$REPO/work/qrp_candidates/exclude_nodes.txt" | tr ',' '\n' | sed '/^$/d' | sort -u | paste -sd,)
NQ=$(squeue -u sebasmos -h | wc -l)
echo "Current squeue count: $NQ"
sb() { sbatch --parsable --exclude="$EXCL" "$@" | cut -d';' -f1; }
pack() {
  local extra=()
  [ -n "$DEP" ] && extra+=(--dependency="afterany:$DEP")
  sb --job-name="$1" --time="$2" --cpus-per-task="$3" "${extra[@]}" --export=ALL,STAGE=stage2,TASKFILE="$4",FIRST="$5",LAST="$6",NPAR="$7",THREADS="$8" t07c_to_pack.sbatch
}

S2=""
add() { S2="${S2:+$S2:}$1"; }
add $(pack QTC_s2_q4  01:30:00 16 tasks_stage2_small.tsv 1 20 4 4)
add $(pack QTC_s2_q8  01:30:00 16 tasks_stage2_small.tsv 21 40 4 4)
for a in 41 45 49 53 57; do
  add $(pack QTC_s2_12 02:30:00 16 tasks_stage2_small.tsv "$a" $((a + 3)) 4 4)
done
for a in 1 5 9 13 17; do
  add $(pack QTC_s2_64 05:30:00 16 tasks_stage2_q64.tsv "$a" $((a + 3)) 4 4)
done
AGG=$(sb --job-name=QTC_agg --dependency="afterany:$S2" --export=ALL,WHAT=stage2 t07c_to_post.sbatch)
echo "$(date) stage2=$S2 agg=$AGG dep=${DEP:-none}" | tee -a jobs_submitted.txt "$L/jobids.txt"
