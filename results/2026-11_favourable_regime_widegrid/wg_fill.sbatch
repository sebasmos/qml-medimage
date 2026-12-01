#!/bin/bash
#SBATCH --job-name=QFW_fill
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node1804
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-1
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid/logs/%x_%A_%a.out
# Amendment 3: units of array task 30 (zz_r1_b0.5, seeds 0 and 1) that sit on a slow node, computed with the unchanged
# wg_run.py on another node. Finished units are skipped by both jobs.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  $PY -u wg_run.py --variant zz_r1_b0.5 --q 16 --seeds 0-1 --model rad-dino --n_jobs 16 && $PY -u wg_run.py --variant zz_r1_b0.5 --q 16 --seeds 1-1 --model medsiglip-448 --n_jobs 16
else
  for q in 11 8 6 4; do $PY -u wg_run.py --variant zz_r1_b0.5 --q $q --seeds 1-1 --n_jobs 16 || exit 1; done
fi
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
