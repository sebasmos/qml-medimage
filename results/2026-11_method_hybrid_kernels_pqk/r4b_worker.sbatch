#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_r4b
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/r4b_%j.log
# CPU worker of round 4b (L57b, T07b at small q, O08b): one task loop (r4b_loop.sh) on 4 cores; stops claiming tasks 15 minutes before the time limit.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
DEADLINE=$(( $(date +%s) + ${B_LIMIT:-21600} - 900 ))
echo "worker job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) deadline=$DEADLINE"
bash -l r4b_loop.sh R$SLURM_JOB_ID $DEADLINE ${TASKFILE:-tasks_r4b.tsv} ${STALE:-100}
echo "worker end=$(date)"
