#!/bin/bash
#SBATCH --job-name=QNZA_to
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --array=20-29,50-59
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459,node1618,node4407,node2301,node2003,node2006,node1602,node1928,node1632,node2618,node2009,node2635,node1902,node1705,node3207,node2623,node2605,node2608,node2633,node1612,node1619,node2007,node3105,node1616,node1622,node3103,node1404,node1300,node1301,node1312,node1918,node1704,node1623,node1625,node1607,node2517,node3311,node1292,node1604,node1381,node1379,node1363,node2515,node2020,node1310,node2604,node2615,node1399,node1400,node2603,node2634,node2806,node2616,node1304,node2413,node2612,node2625,node1299,node2705,node1915,node1916,node1291,node1318,node1294,node3308,node3310,node2428,node1305,node1922,node2005
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_all_rows_train_only/logs/%x_%A_%a.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export QSEC_NZA_WORK="/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qnz_noise_v3_all_rows_to_work"
export QNZ_WORK="$QSEC_NZA_WORK"
cd "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_all_rows_train_only"
echo "array=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) cpu=$(grep -m1 \"model name\" /proc/cpuinfo | cut -d: -f2) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/orcd/pool/005/sebasmos/envs/qml-medimage-aer/bin/python -u nza_to_run.py --tasks "$SLURM_ARRAY_TASK_ID" --rows all --threads 16   --out "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_all_rows_train_only/parts"   --work-dir "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qnz_noise_v3_all_rows_to_work"
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
