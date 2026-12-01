#!/bin/bash
#SBATCH --job-name=QPC_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pool_coverage/logs/%x_%j.log
# Aggregate production counts from parts/part_full.json (never smoke/) into summary CSV/JSON/MD files.
# No git commands in this job.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_pool_coverage/pc_agg.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
mkdir -p results/2026-11_pool_coverage/logs
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_pool_coverage/pc_aggregate.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
