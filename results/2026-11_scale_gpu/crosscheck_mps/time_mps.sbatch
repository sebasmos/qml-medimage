#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH --job-name=time_mps
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage-draft/results/2026-11_scale_gpu/crosscheck_mps/time_mps_%j.log
module load miniforge/24.3.0-0
conda activate qml-medimage
cd /home/sebasmos/orcd/pool/code/QML-MedImage-draft/results/2026-11_scale_gpu/crosscheck_mps
echo "host=$(hostname) start=$(date) load=$(cut -d' ' -f1-3 /proc/loadavg)"
python -u time_mps.py --workers 8 --repeats 3
echo "exit=$? end=$(date)"
