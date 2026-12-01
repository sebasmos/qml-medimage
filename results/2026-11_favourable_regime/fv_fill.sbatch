#!/bin/bash
#SBATCH --job-name=QFV_fill
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-14
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime/logs/%x_%A_%a.out
# X15 favourable regime, amendment 2: the (cell, seed) units of the primary set that array 28736008 did not
# finish (task 0 stalled, task 10 too slow for its limit). Same fv_run.py, same units, same output files.
# One python call per unit with a 45 minute watchdog and up to 3 attempts; finished units are skipped.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
# index -> "variant seed encoders"
UNITS=(
 "bsp_b1 1 medsiglip-448,rad-dino" "bsp_b1 2 medsiglip-448,rad-dino" "bsp_b1 3 medsiglip-448,rad-dino"
 "bsp_b1 4 medsiglip-448,rad-dino" "bsp_b1 5 medsiglip-448,rad-dino" "bsp_b1 6 medsiglip-448,rad-dino"
 "bsp_b1 7 medsiglip-448,rad-dino" "bsp_b1 8 medsiglip-448,rad-dino" "bsp_b1 9 medsiglip-448,rad-dino"
 "hwe_r2_b1 7 medsiglip-448" "hwe_r2_b1 7 rad-dino" "hwe_r2_b1 8 medsiglip-448" "hwe_r2_b1 8 rad-dino"
 "hwe_r2_b1 9 medsiglip-448" "hwe_r2_b1 9 rad-dino"
)
read -r VAR SEED MODELS <<< "${UNITS[$SLURM_ARRAY_TASK_ID]}"
echo "fill task=$SLURM_ARRAY_TASK_ID variant=$VAR seed=$SEED encoders=$MODELS host=$(hostname) start=$(date)"
FAIL=0
for M in ${MODELS//,/ }; do
  for Q in 4 6 8 11 16; do
    OK=0
    for TRY in 1 2 3; do
      timeout 45m "$PY" -u fv_run.py --variant "$VAR" --model "$M" --q "$Q" --seeds "$SEED" --n_jobs 16
      RC=$?
      if [ $RC -eq 0 ]; then OK=1; break; fi
      echo "unit $VAR $M q=$Q seed=$SEED attempt $TRY ended with code $RC (124 = watchdog) at $(date)"
    done
    [ $OK -eq 1 ] || FAIL=1
  done
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
