#!/bin/bash
#SBATCH --job-name=F4_agg
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node2104,node2417,node3902
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4/logs/%x_%j.out
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
n=$(ls parts 2>/dev/null | wc -l); echo "parts=$n"
if [ "$n" -lt 80 ]; then echo "only $n of 80 tasks done, not aggregating"; exit 0; fi
OMP_NUM_THREADS=4 python -u f4_aggregate.py
