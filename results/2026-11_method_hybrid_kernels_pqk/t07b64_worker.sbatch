#!/bin/bash
#SBATCH --partition=mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_t07b64
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/t07b64_%j.log
# Heavy worker of T07b at q = 64 (about 2 hours per run), preemptable, requeue; a preempted run resumes from its step checkpoints; locks go stale after 420 minutes.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
DEADLINE=$(( $(date +%s) + ${B_LIMIT:-57600} - 900 ))
echo "worker job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) deadline=$DEADLINE"
bash -l r4b_loop.sh R$SLURM_JOB_ID $DEADLINE ${TASKFILE:-tasks_t07b64.tsv} ${STALE:-420}
echo "worker end=$(date)"
