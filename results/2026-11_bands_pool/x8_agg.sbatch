#!/bin/bash
#SBATCH --job-name=QBP_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_pool/logs/%x_%j.out
# X8 aggregation (no git here): writes all_results.csv, cell_means.csv, comparison.csv, reading.csv, reference_band_a_2370.csv, summary.md
# submit: sbatch --dependency=afterany:<array job id> results/2026-11_bands_pool/x8_agg.sbatch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_pool
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u x8_aggregate.py --jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
