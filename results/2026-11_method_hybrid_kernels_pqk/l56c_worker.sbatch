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
#SBATCH --job-name=hk_l56c
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/l56c_%j.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
DEADLINE=$(( $(date +%s) + ${B_LIMIT:-21600} - 900 ))
echo "worker job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) deadline=$DEADLINE"
bash -l l56c_loop.sh R$SLURM_JOB_ID $DEADLINE
echo "worker end=$(date)"
