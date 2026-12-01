#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --job-name=noise_time
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_noise/logs/noise_time_%A_%a.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
for Q in 4 6; do
  python -u results/2026-11_noise/run.py --mode time --q $Q --seed 0 --n-pairs 1000 --threads 8 --batch 1000
done
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
