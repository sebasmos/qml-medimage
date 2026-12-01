#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node1296,node2416,node2607,node2608
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=QLB2_agg
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_tier3_labels_v2/logs/%x_%j.log
# Aggregation only (no git). Submit with --dependency=afterany:<array job id>.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u results/2026-11_tier3_labels_v2/aggregate_labels_v2.py
