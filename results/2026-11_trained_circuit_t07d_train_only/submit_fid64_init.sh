#!/bin/bash
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07d_train_only
L=$REPO/work/t07d_to_private/logs
mkdir -p "$L"
cd "$D"
EXCL=$(tr '\n' ',' < "$REPO/work/qrp_candidates/exclude_nodes.txt" | tr ',' '\n' | sed '/^$/d' | sort -u | paste -sd,)
EXCL="$EXCL,node1606"
echo "Current squeue count: $(squeue -u sebasmos -h | wc -l)"
J=""
for a in 1 5 9 13; do
  id=$(sbatch --parsable --exclude="$EXCL" --job-name=QTD_f64i --export=ALL,FIRST="$a",LAST=$((a + 3)) t07d_to_fid64_init.sbatch | cut -d';' -f1)
  J="${J:+$J:}$id"
  echo "submitted $id (lines $a..$((a + 3)))"
done
echo "$(date) fid64_init=$J" | tee -a jobs_submitted.txt "$L/jobids.txt"
