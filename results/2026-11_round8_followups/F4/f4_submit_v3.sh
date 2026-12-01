#!/bin/bash
# F4 v3 submit lines (RUNBOOK_F4.md Amendment 3).  Run from this folder.  At most 2 GPUs are held by F4 jobs in total.
# usage: bash f4_submit_v3.sh probe      self-test (must give max abs diff 0) then the timing probe, one a100, 32 CPUs, 1 h 30
#        bash f4_submit_v3.sh pilot      only if the Amendment 3 projection is at or below 36 GPU-hours: prefill and pilot rounds, resumable chain of 3 jobs
cd "$(dirname "$0")"
case "$1" in
  probe) sbatch --parsable --job-name=F4_probe_v3 --gres=gpu:a100:1 f4_job_v3.sbatch probe ;;
  pilot) J=$(sbatch --parsable --job-name=F4_v3pilot1 --gres=gpu:a100:1 --time=06:00:00 f4_job_v3.sbatch pilotall); echo $J
         for k in 2 3; do J=$(sbatch --parsable --dependency=afterany:$J --job-name=F4_v3pilot$k --gres=gpu:a100:1 --time=06:00:00 f4_job_v3.sbatch pilotall); echo $J; done ;;
  *) echo "usage: bash f4_submit_v3.sh probe|pilot" ;;
esac
