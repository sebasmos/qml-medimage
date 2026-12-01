#!/bin/bash
#SBATCH --job-name=QFDP_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_disjoint_pool/logs/%x_%j.log
# Aggregate Tier 2a and Tier 2b production parts in parts/ ONLY (never smoke/). No git commands.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_favourable_regime_disjoint_pool/fdp_agg.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_favourable_regime_disjoint_pool/fdp_aggregate.py
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
