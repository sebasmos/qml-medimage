#!/bin/bash
# F4 v3b submit lines (RUNBOOK_F4.md Amendment 3b).  Run from this folder.  GPU stages hold one a100 each, one after the other; fits are CPU-only arrays.
# usage: bash f4_submit_v3b.sh pilot    kernels (GPU) -> fits array 0-31 (CPU, two links, the second resumes) -> pilot rounds (GPU): pilot_echo.json, grids_v3.json
#        bash f4_submit_v3b.sh prod     only after grids_v3.json and pilot_echo.json are committed and pushed:
#                                       kernels (GPU) -> fits array 0-79 (CPU, two links) -> worker (GPU) -> aggregation (CPU, no git)
cd "$(dirname "$0")"
G="--gres=gpu:a100:1 --cpus-per-task=32 --mem=96G"
case "$1" in
  pilot) N=31 ;;
  prod)  N=79; [ -f grids_v3.json ] || { echo "grids_v3.json missing"; exit 1; } ;;
  *) echo "usage: bash f4_submit_v3b.sh pilot|prod"; exit 1 ;;
esac
K=$(sbatch --parsable --job-name=F4_k_$1 $G --time=02:00:00 f4_job_v3b.sbatch kernels $1); echo kernels $K
A=$(sbatch --parsable --job-name=F4_fit_$1 --array=0-$N --dependency=afterok:$K f4_job_v3b.sbatch fits $1); echo fits $A
B=$(sbatch --parsable --job-name=F4_fit2_$1 --array=0-$N --dependency=afterany:$A f4_job_v3b.sbatch fits $1); echo fits2 $B
if [ "$1" = "pilot" ]; then
  P=$(sbatch --parsable --job-name=F4_pilot_v3b $G --time=03:00:00 --dependency=afterany:$B f4_job_v3b.sbatch pilot); echo pilot $P
else
  W=$(sbatch --parsable --job-name=F4_work_v3b $G --time=04:00:00 --dependency=afterany:$B f4_job_v3b.sbatch worker); echo worker $W
  W2=$(sbatch --parsable --job-name=F4_work2_v3b $G --time=04:00:00 --dependency=afterany:$W f4_job_v3b.sbatch worker); echo worker2 $W2
  sbatch --parsable --job-name=F4_agg_v3b --cpus-per-task=4 --mem=32G --time=02:00:00 --dependency=afterany:$W2 f4_job_v3b.sbatch agg
fi
