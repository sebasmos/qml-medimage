#!/bin/bash
# Band refit array. Tasks 0-32: rerun_v2 cells (3 encoders x 11 q). Tasks 33-40: best_classical cells (2 encoders x {4, 8, 16, full}).
# Submit from the clone root:
#   sbatch --job-name=QBA_disc --export=ALL,ARM=disc,SEEDS=0-9      results/2026-11_bands_holm/run_bands.sbatch
#   sbatch --job-name=QBA_hold --export=ALL,ARM=holdout,SEEDS=10-19 results/2026-11_bands_holm/run_bands.sbatch
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-40
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_bands_holm/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
T=$SLURM_ARRAY_TASK_ID
echo "task=$T arm=$ARM seeds=$SEEDS host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
if [ "$T" -lt 33 ]; then
  MODELS=(medsiglip-v2 rad-dino vit-b32-timm); QS=(2 3 4 5 6 8 9 10 11 12 16)
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8        # as run_rerun_v2.sbatch
  $PY -u results/2026-11_bands_holm/refit.py rerun --model "${MODELS[$((T / 11))]}" --q "${QS[$((T % 11))]}" --seeds "$SEEDS" --arm "$ARM" --n_jobs 8 ${OUTDIR:+--out "$OUTDIR"}
else
  U=$((T - 33)); MODELS=(medsiglip-448-v2 rad-dino); FS=(4 8 16 full)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1        # as run_r1.sbatch
  $PY -u results/2026-11_bands_holm/refit.py bestcl --model "${MODELS[$((U / 4))]}" --fs "${FS[$((U % 4))]}" --seeds "$SEEDS" --arm "$ARM" --n_jobs 8 ${OUTDIR:+--out "$OUTDIR"}
fi
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
