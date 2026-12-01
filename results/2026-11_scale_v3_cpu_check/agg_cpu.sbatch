#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node1632,node2610,node2635,node2805,node3006,node3207,node1702
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --job-name=QSC3w_aggcpu
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs/agg_cpu_%j.log
# Aggregation and independent recount of the CPU-type check (no git).
# Submit from the clone root: sbatch results/2026-11_scale_v3_cpu_check/agg_cpu.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
HEREDIR=results/2026-11_scale_v3_cpu_check
cd "$CLONE" || exit 1
export PYTHONDONTWRITEBYTECODE=1
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u $HEREDIR/aggregate_cpu.py; RC1=$?
echo "aggregate_cpu exit=$RC1"
"$PY" -u $HEREDIR/recount_cpu.py; RC2=$?
echo "recount_cpu exit=$RC2 end=$(date)"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ]
