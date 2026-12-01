#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=xcheck_mps
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage-draft/results/2026-11_scale_gpu/crosscheck_mps/xcheck_%j.log
module load miniforge/24.3.0-0
conda activate qml-medimage
cd /home/sebasmos/orcd/pool/code/QML-MedImage-draft/results/2026-11_scale_gpu/crosscheck_mps
echo "host=$(hostname) start=$(date)"
python -u crosscheck_mps.py --workers 8 --tag "$1"
echo "exit=$? end=$(date)"
