#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node1296,node2416,node2607,node2608
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --requeue
#SBATCH --job-name=QLB2_labels
#SBATCH --array=0-29
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_tier3_labels_v2/logs/%x_%A_%a.log
# Other labels on clean embeddings, one (encoder, q, label) per task, seeds inside. See RUNBOOK.md.
# Overrides for the smoke test: sbatch --job-name=QLB2_smoke --array=0,29 --export=ALL,SEEDS=0,OUTSUB=smoke
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
SEEDS=${SEEDS:-0-9}
OUTSUB=${OUTSUB:-parts}
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) seeds=$SEEDS out=$OUTSUB"
"$PY" -u results/2026-11_tier3_labels_v2/run.py --index "$SLURM_ARRAY_TASK_ID" --seeds "$SEEDS" \
  --out "results/2026-11_tier3_labels_v2/$OUTSUB"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
