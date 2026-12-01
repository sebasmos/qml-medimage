#!/bin/bash
# F4 v3c submit lines (RUNBOOK_F4.md Amendment 3c).  Run from this folder.  At most one a100 at a time; folds and fits are CPU only.
# usage: bash f4_submit_v3c.sh pilot    folds of the stored pilot Gram matrices (CPU, on nodes known to reproduce them) -> fits array of the 14 pilot tasks
#                                       that never ran a fit (two links, the second resumes) -> pilot rounds (GPU): pilot_echo.json, grids_v3.json
#        bash f4_submit_v3c.sh prod     only after grids_v3.json and pilot_echo.json are committed and pushed:
#                                       kernels and folds (GPU) -> fits array 0-79 (CPU, two links) -> worker (GPU, two links) -> aggregation (CPU, no git)
cd "$(dirname "$0")"
G="--gres=gpu:a100:1 --cpus-per-task=32 --mem=96G"
# nodes on which the v3b fit jobs of 11 and 12 Nov reproduced the signature of the stored pilot Gram matrices (each node name is a Slurm feature)
OKN="node1375|node1376|node1379|node1382|node1383|node1391|node1620|node1900|node2515|node3009|node3102|node3619|node4009|node4117|node4901|node3900"
case "$1" in
  pilot)
    F=$(sbatch --parsable --job-name=F4_fold_pilot --constraint="$OKN" --cpus-per-task=4 --mem=32G --time=00:40:00 f4_job_v3c.sbatch foldstore pilot); echo folds $F
    A=$(sbatch --parsable --job-name=F4_fit3_pilot --array=0,4,5,8,9,11,18,20,21,22,23,29,30,31 --dependency=afterok:$F f4_job_v3c.sbatch fits pilot); echo fits $A
    B=$(sbatch --parsable --job-name=F4_fit4_pilot --array=0,4,5,8,9,11,18,20,21,22,23,29,30,31 --dependency=afterany:$A f4_job_v3c.sbatch fits pilot); echo fits2 $B
    P=$(sbatch --parsable --job-name=F4_pilot_v3c $G --time=03:00:00 --dependency=afterany:$B f4_job_v3c.sbatch pilot); echo pilot $P ;;
  prod)
    [ -f grids_v3.json ] || { echo "grids_v3.json missing"; exit 1; }
    K=$(sbatch --parsable --job-name=F4_k_prod $G --time=02:00:00 f4_job_v3c.sbatch kernels prod); echo kernels $K
    A=$(sbatch --parsable --job-name=F4_fit_prod --array=0-79 --dependency=afterok:$K f4_job_v3c.sbatch fits prod); echo fits $A
    B=$(sbatch --parsable --job-name=F4_fit2_prod --array=0-79 --dependency=afterany:$A f4_job_v3c.sbatch fits prod); echo fits2 $B
    W=$(sbatch --parsable --job-name=F4_work_v3c $G --time=04:00:00 --dependency=afterany:$B f4_job_v3c.sbatch worker); echo worker $W
    W2=$(sbatch --parsable --job-name=F4_work2_v3c $G --time=04:00:00 --dependency=afterany:$W f4_job_v3c.sbatch worker); echo worker2 $W2
    sbatch --parsable --job-name=F4_agg_v3c --cpus-per-task=4 --mem=32G --time=02:00:00 --dependency=afterany:$W2 f4_job_v3c.sbatch agg ;;
  *) echo "usage: bash f4_submit_v3c.sh pilot|prod"; exit 1 ;;
esac
