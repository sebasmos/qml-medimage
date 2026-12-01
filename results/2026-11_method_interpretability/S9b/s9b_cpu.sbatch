#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_main/results/2026-11_method_interpretability/S9b/logs/%x_%j.out
# submit as: sbatch --job-name=S9b_cpu_<partial|disagree|ref> --partition=mit_normal s9b_cpu.sbatch <partial|disagree|ref>
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd /home/sebasmos/orcd/pool/code/quantum/_wt_main/results/2026-11_method_interpretability/S9b
python -u s9b_cpu.py "$1" --boot 1000
echo "rc=$? end=$(date)"
