#!/bin/bash
#SBATCH --job-name=QE8_agg
#SBATCH --partition=mit_normal
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_multigpu_l40s_same_node/logs/%x_%j.log
# Cluster-side aggregation, submitted with --dependency=afterany:<id of the 4-GPU job>. Writes summary.md, summary.csv and
# runs.csv from out/<node>/results.jsonl, and timing_breakdown.csv and timing_breakdown.md if a node has all 18 runs.
# It does not commit anything; the commit is a manual step (REPRODUCE.md, finish_l40s.sh).
set -u
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_multigpu_l40s_same_node
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd $D || exit 2
echo "aggregation job $SLURM_JOB_ID on $(hostname -s) $(date '+%F %T')"
ls -d out/*/ 2>/dev/null; cat out/*/COMPLETE 2>/dev/null
$PY aggregate_l40s.py --root out --label l40s
echo "aggregation exit code $? $(date '+%F %T')"
$PY timing_breakdown.py --root out --label l40s --logs 'logs/QE8_l40sx4_*.log' > /dev/null
echo "breakdown exit code $? $(date '+%F %T')"
