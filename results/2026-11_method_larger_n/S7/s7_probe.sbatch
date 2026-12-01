#!/bin/bash
#SBATCH --job-name=S7_probe
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S7/logs/%x_%j.out
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
echo "host=$(hostname) job=$SLURM_JOB_ID"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S7
python -u s7_probe.py
