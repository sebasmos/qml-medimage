#!/bin/bash
#SBATCH --job-name=QSDP_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_scale_disjoint_pool/logs/%x_%j.log
# Aggregate production part files in parts/ (never smoke/) into summary tables and decision.json.
# Pass EXTRA_ARGS="--allow-2enc" ONLY if ViT-B/32 is documented blocked. No git commands in this job.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) extra=${EXTRA_ARGS:-}"
"$PY" -u results/2026-11_scale_disjoint_pool/scale_dp_aggregate.py ${EXTRA_ARGS:-}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
