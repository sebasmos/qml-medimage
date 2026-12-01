#!/bin/bash
#SBATCH --job-name=F2_cpu
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F2/logs/%x_%j.out
# usage: sbatch --job-name=F2_cpu_c64 f2_cpu.sbatch disagree --prec c64   |   sbatch --job-name=F2_agg f2_cpu.sbatch f2a
set -u
export PATH=/home/sebasmos/orcd/pool/envs/qml-embed/bin:$PATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F2
python -u f2_aggregate.py "$@"
