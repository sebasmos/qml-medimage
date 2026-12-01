#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --job-name=QSC3_agg
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3/logs/agg_%j.log
# Aggregation only (no git). Submit with --dependency=afterany:<array job id>.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 1
"$PY" -u results/2026-11_scale_v3/aggregate.py
