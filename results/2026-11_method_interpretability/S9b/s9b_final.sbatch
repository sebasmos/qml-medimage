#!/bin/bash
#SBATCH --job-name=S9b_final
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_main/results/2026-11_method_interpretability/S9b/logs/%x_%j.out
# submit as: sbatch --dependency=afterany:<gpu chain ids> --partition=mit_normal,mit_preemptable s9b_final.sbatch
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH
cd /home/sebasmos/orcd/pool/code/quantum/_wt_main/results/2026-11_method_interpretability/S9b
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
python -u s9b_final.py
echo "rc=$? end=$(date)"
