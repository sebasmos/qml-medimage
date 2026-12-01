#!/bin/bash
# F4 chain exactly as submitted on 11 Nov 2026 (options copied from sacct SubmitLine; job ids 28703723 to 28703730).  Record of what ran, kept so the launch
# is not only in the scheduler database.  Run from this folder.  Superseded for new submissions by f4_submit_v3.sh (RUNBOOK_F4.md Amendment 3).
cd "$(dirname "$0")"
O="--partition=mit_preemptable --gres=gpu:h200:1 --cpus-per-task=12 --mem=64G --exclude=node1700,node1801,node2104,node2417,node3902 --export=ALL,S9_THREADS=10"
J=$(sbatch --parsable --job-name=F4_pilot1 $O --time=02:00:00 f4_job.sbatch pilotall)
J=$(sbatch --parsable --job-name=F4_pilot2 $O --time=02:00:00 --dependency=afterany:$J f4_job.sbatch pilotall)
J=$(sbatch --parsable --job-name=F4_pilot3 $O --time=02:00:00 --dependency=afterany:$J f4_job.sbatch pilotall)
for k in 1 2 3 4; do J=$(sbatch --parsable --job-name=F4_work$k $O --time=03:00:00 --dependency=afterany:$J f4_job.sbatch worker); done
sbatch --parsable --dependency=afterany:$J f4_agg.sbatch
