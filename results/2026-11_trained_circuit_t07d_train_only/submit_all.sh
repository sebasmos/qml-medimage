#!/bin/bash
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07d_train_only
L=$REPO/work/t07d_to_private/logs
mkdir -p "$L"
cd "$D"
EXCL=$(tr '\n' ',' < "$REPO/work/qrp_candidates/exclude_nodes.txt" | tr ',' '\n' | sed '/^$/d' | sort -u | paste -sd,),node1606
NQ=$(squeue -u sebasmos -h | wc -l)
echo "Current squeue count: $NQ"
J=""
sb() {
  local id
  id=$(sbatch --parsable --exclude="$EXCL" "$@" | cut -d';' -f1)
  J="${J:+$J:}$id"
  echo "$(date) $id $*" >> "$L/jobids.txt"
  echo "submitted $id"
}
# Stage A: 4 packed jobs (q=4,8,12 in 1 job; q=64 in 3 jobs of 7,7,6 runs)
sb --job-name=QTD_As  --time=02:00:00 --cpus-per-task=16 --export=ALL,STAGE=A,TASKFILE=tasks_small.tsv,FIRST=1,LAST=60,NPAR=4,PAR=0,THREADS=4 t07d_to_job.sbatch
sb --job-name=QTD_AL1 --time=02:00:00 --cpus-per-task=16 --export=ALL,STAGE=A,TASKFILE=tasks_q64.tsv,FIRST=1,LAST=7,NPAR=4,PAR=3,THREADS=1 t07d_to_job.sbatch
sb --job-name=QTD_AL2 --time=02:00:00 --cpus-per-task=16 --export=ALL,STAGE=A,TASKFILE=tasks_q64.tsv,FIRST=8,LAST=14,NPAR=4,PAR=3,THREADS=1 t07d_to_job.sbatch
sb --job-name=QTD_AL3 --time=02:00:00 --cpus-per-task=16 --export=ALL,STAGE=A,TASKFILE=tasks_q64.tsv,FIRST=15,LAST=20,NPAR=4,PAR=3,THREADS=1 t07d_to_job.sbatch
# Stage B: 9 packed jobs (q=4,8 in 1 job; q=12 in 3 jobs; q=64 in 5 jobs of 4 runs)
sb --job-name=QTD_Bs  --time=01:30:00 --cpus-per-task=16 --export=ALL,STAGE=B,TASKFILE=tasks_small.tsv,FIRST=1,LAST=40,NPAR=4,PAR=0,THREADS=4 t07d_to_job.sbatch
sb --job-name=QTD_Bm1 --time=02:30:00 --cpus-per-task=16 --export=ALL,STAGE=B,TASKFILE=tasks_small.tsv,FIRST=41,LAST=47,NPAR=4,SPLIT=1,PAR=0,THREADS=2 t07d_to_job.sbatch
sb --job-name=QTD_Bm2 --time=02:30:00 --cpus-per-task=16 --export=ALL,STAGE=B,TASKFILE=tasks_small.tsv,FIRST=48,LAST=54,NPAR=4,SPLIT=1,PAR=0,THREADS=2 t07d_to_job.sbatch
sb --job-name=QTD_Bm3 --time=02:30:00 --cpus-per-task=16 --export=ALL,STAGE=B,TASKFILE=tasks_small.tsv,FIRST=55,LAST=60,NPAR=4,SPLIT=1,PAR=0,THREADS=2 t07d_to_job.sbatch
for a in 1 5 9 13 17; do
  sb --job-name=QTD_BL --time=08:00:00 --cpus-per-task=16 --export=ALL,STAGE=B,TASKFILE=tasks_q64.tsv,FIRST="$a",LAST=$((a + 3)),NPAR=4,SPLIT=1,PAR=3,THREADS=1 t07d_to_job.sbatch
done
AGG=$(sbatch --parsable --exclude="$EXCL" --dependency="afterany:$J" t07d_to_post.sbatch | cut -d';' -f1)
echo "$(date) all=$J agg=$AGG" | tee -a jobs_submitted.txt "$L/jobids.txt"
