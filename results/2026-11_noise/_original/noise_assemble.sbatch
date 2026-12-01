#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=noise_asm
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise/logs/noise_asm_%j.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) start=$(date)"
set -e
for Q in 4 6; do for S in 0 1 2; do
  python -u results/2026-11_noise/noise_qsvm.py --mode assemble --q $Q --seed $S --n-chunks 4
done; done
python -u results/2026-11_noise/noise_qsvm.py --mode aggregate --qs 4,6 --seeds 0,1,2
echo "exit=$? end=$(date)"
