#!/bin/bash
# Clean-export band refit (RUNBOOK.md of this folder). Same cells, CPUs, memory and thread settings as
# ../run_bands.sbatch; the code runs from the export, not from the clone.
# Tasks 0-32: rerun_v2 cells (3 encoders x 11 q). Tasks 33-40: best_classical cells (2 encoders x {4, 8, 16, full}).
#   sbatch --job-name=QE9_disc  --export=ALL,EXPORT=<export>,ARM=disc,SEEDS=0-9        e9_work.sbatch
#   sbatch --job-name=QE9_hold  --export=ALL,EXPORT=<export>,ARM=holdout,SEEDS=10-19   e9_work.sbatch
#   sbatch --job-name=QE9_smoke --array=0 --export=ALL,EXPORT=<export>,ARM=smoke       e9_work.sbatch
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-40
#SBATCH --output=/orcd/pool/005/sebasmos/qe9_clean_refit/logs/%x_%A_%a.log
: "${EXPORT:?EXPORT (root of the git archive export) is required}" "${ARM:?ARM is required}"
cd "$EXPORT" || exit 2
F=results/2026-11_bands_holm/clean_export_2026-11-14
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export QE9_EXPORT="$EXPORT" QE9_WORK=/orcd/pool/005/sebasmos/qe9_clean_refit
export PYTHONPATH="$EXPORT/$F/pyhook:$EXPORT" PYTHONPYCACHEPREFIX=/tmp/qe9_pyc_${SLURM_JOB_ID}
T=$SLURM_ARRAY_TASK_ID
echo "task=$T arm=$ARM seeds=$SEEDS host=$(hostname) start=$(date) export=$EXPORT commit=$(cat $QE9_WORK/export_commit.txt)"
RC=0
if [ "$ARM" = smoke ]; then
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
  $PY -u $F/e9_driver.py refit rerun --model rad-dino --q 4 --seeds 0-0 --arm smoke --n_jobs 8 || RC=1
  $PY -u $F/e9_driver.py refit rerun --model rad-dino --q 4 --seeds 10-10 --arm smoke --n_jobs 8 || RC=1
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  $PY -u $F/e9_driver.py refit bestcl --model rad-dino --fs 4 --seeds 0-0 --arm smoke --n_jobs 8 || RC=1
  $PY -u $F/e9_driver.py smokecheck || RC=1
elif [ "$T" -lt 33 ]; then
  MODELS=(medsiglip-v2 rad-dino vit-b32-timm); QS=(2 3 4 5 6 8 9 10 11 12 16)
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8        # as ../run_bands.sbatch
  $PY -u $F/e9_driver.py refit rerun --model "${MODELS[$((T / 11))]}" --q "${QS[$((T % 11))]}" --seeds "$SEEDS" --arm "$ARM" --n_jobs 8 || RC=1
else
  U=$((T - 33)); MODELS=(medsiglip-448-v2 rad-dino); FS=(4 8 16 full)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1        # as ../run_bands.sbatch
  $PY -u $F/e9_driver.py refit bestcl --model "${MODELS[$((U / 4))]}" --fs "${FS[$((U % 4))]}" --seeds "$SEEDS" --arm "$ARM" --n_jobs 8 || RC=1
fi
rm -rf /tmp/qe9_pyc_${SLURM_JOB_ID}
echo "exit=$RC end=$(date)"
exit $RC
