#!/bin/bash
#SBATCH --job-name=QFW_fill2
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node1804,node1404
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid/logs/%x_%A_%a.out
# Amendment 4: bsp_r2 seeds 14 and 15 (array task 7 produced no output in 2 h 12 min and was cancelled) and the last units
# of seed 17 (array task 8, slow node), with the unchanged wg_run.py. Finished units are skipped.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
SEED=(14 14 14 15 15 15)
QS=("16" "11 4" "8 6" "16" "11 4" "8 6")
i=$SLURM_ARRAY_TASK_ID
for q in ${QS[$i]}; do $PY -u wg_run.py --variant bsp_r2 --q $q --seeds ${SEED[$i]}-${SEED[$i]} --n_jobs 16 || exit 1; done
if [ "$i" = 0 ]; then $PY -u wg_run.py --variant bsp_r2 --q 16 --seeds 17-17 --model rad-dino --n_jobs 16 || exit 1; fi
if [ "$i" = 3 ]; then $PY -u wg_run.py --variant bsp_r2 --q 16 --seeds 17-17 --model medsiglip-448 --n_jobs 16 || exit 1; fi
echo "exit=0 end=$(date)"
