#!/bin/bash
#SBATCH --job-name=S5_probe
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S5/logs/%x_%j.out
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n5/results/2026-11_method_larger_n/S5
python -u s5_probe.py
echo "rc=$? end=$(date)"
