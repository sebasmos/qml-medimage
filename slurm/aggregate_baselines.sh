#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=agg_base
#SBATCH --output=results/2026-11_baselines/logs/aggregate_%j.log
#SBATCH --error=results/2026-11_baselines/logs/aggregate_%j.log
# Run after the array finishes:  sbatch --dependency=afterok:<ARRAY_ID> slurm/aggregate_baselines.sh
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
python -u scripts/aggregate_baselines.py \
    --parts_dir results/2026-11_baselines/parts \
    --master_long tests/analysis/multiseed_aggregate/master_long.csv \
    --output_dir results/2026-11_baselines
