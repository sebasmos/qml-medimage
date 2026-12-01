#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=effrank
#SBATCH --array=0-4%2
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_effrank/logs/effrank_%A_%a.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
QS=(4 6 8 11 16)
Q=${QS[$SLURM_ARRAY_TASK_ID]}
echo "q=$Q host=$(hostname) start=$(date)"
python -u results/2026-11_effrank/effrank_multiseed.py --q "$Q" --seeds 0-9 --out results/2026-11_effrank
echo "exit=$? end=$(date)"
