#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_b02w
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/b02w_%j.log
# CPU worker of B02a and B01b (RUNBOOK.md): one task loop (b02_loop.sh) on 4 cores; KIND = $B_KIND (default b02, or b01b). The loop stops claiming tasks 15 minutes before the time limit
# (the longest single run seen at q = 256 took 43 minutes, so a task started before that may end after it; a preempted or cut task leaves a lock that goes stale after 90 minutes and its outputs are skipped on the next pass).
# Submitted as workers, not as an array, because the per-user submit limit (about 64 jobs) is smaller than the number of tasks.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
DEADLINE=$(( $(date +%s) + ${B_LIMIT:-21600} - 900 ))
echo "worker job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) kind=${B_KIND:-b02} deadline=$DEADLINE"
bash -l b02_loop.sh ${B_KIND:-b02} W$SLURM_JOB_ID $DEADLINE
echo "worker end=$(date)"
