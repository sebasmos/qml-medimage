#!/bin/bash
# Two-repetition band array, 42 tasks (encoder e = T % 3):
#   T  0-11: the four cells q = 4, 6, 8, 11 of one encoder and one seed chunk (0-4, 5-9, 10-14, 15-19), one after the other
#   T 12-41: the cell q = 16 of one encoder and two seeds (2p, 2p + 1 with p = (T - 12) / 3)
# Submit from the clone root:  sbatch results/2026-11_bands_two_repetition/run_qr2.sbatch
#SBATCH --job-name=QR2_bands
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-41
#SBATCH --output=/orcd/pool/005/sebasmos/qr2_bands/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
RUN=results/2026-11_bands_two_repetition/run.py
T=$SLURM_ARRAY_TASK_ID
MODELS=(medsiglip-v2 rad-dino vit-b32-timm); CHUNKS=(0-4 5-9 10-14 15-19)
M=${MODELS[$((T % 3))]}
RC=0
if [ "$T" -lt 12 ]; then
  S=${CHUNKS[$((T / 3))]}
  echo "task=$T model=$M seeds=$S q=4,6,8,11 host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
  for Q in 4 6 8 11; do $PY -u $RUN cell --model "$M" --q "$Q" --seeds "$S" --n_jobs 8 || RC=1; done
else
  P=$(((T - 12) / 3)); S="$((2 * P)),$((2 * P + 1))"
  echo "task=$T model=$M seeds=$S q=16 host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
  $PY -u $RUN cell --model "$M" --q 16 --seeds "$S" --n_jobs 8 || RC=1
fi
echo "exit=$RC end=$(date)"
exit $RC
