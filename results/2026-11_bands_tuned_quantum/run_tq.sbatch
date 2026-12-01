#!/bin/bash
# Tuned-quantum band array, 36 tasks (encoder e = T % 3, seed chunk c = (T % 12) / 3; chunks 0-4, 5-9, 10-14, 15-19):
#   T  0-11: the ten cells q = 2 to 12 of one encoder and one seed chunk, one after the other
#   T 12-23: the cell q = 16
#   T 24-35: the Band C candidates on the full embedding
# Submit from the clone root:  sbatch results/2026-11_bands_tuned_quantum/run_tq.sbatch
#SBATCH --job-name=QTQ_bands
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-35
#SBATCH --output=/orcd/pool/005/sebasmos/qtq_bands_tuned/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
RUN=results/2026-11_bands_tuned_quantum/run.py
T=$SLURM_ARRAY_TASK_ID
MODELS=(medsiglip-v2 rad-dino vit-b32-timm); CHUNKS=(0-4 5-9 10-14 15-19)
M=${MODELS[$((T % 3))]}; S=${CHUNKS[$(((T % 12) / 3))]}
echo "task=$T model=$M seeds=$S host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
if [ "$T" -lt 12 ]; then
  for Q in 2 3 4 5 6 8 9 10 11 12; do $PY -u $RUN cell --model "$M" --q "$Q" --seeds "$S" --n_jobs 8 || RC=1; done
elif [ "$T" -lt 24 ]; then
  $PY -u $RUN cell --model "$M" --q 16 --seeds "$S" --n_jobs 8 || RC=1
else
  $PY -u $RUN full --model "$M" --seeds "$S" --n_jobs 8 || RC=1
fi
echo "exit=$RC end=$(date)"
exit $RC
