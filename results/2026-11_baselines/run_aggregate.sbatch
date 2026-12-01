#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=agg_base
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_baselines/logs/agg_base_%A_%a.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u results/2026-11_baselines/run.py --aggregate --parts_dir results/2026-11_baselines/parts --master_long tests/analysis/multiseed_aggregate/master_long.csv --output_dir results/2026-11_baselines
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
