#!/bin/bash
#SBATCH --job-name=QNZT_q8
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --array=0-9
#SBATCH --exclude=node1291,node1292,node1294,node1299,node1300,node1301,node1304,node1305,node1310,node1312,node1318,node1363,node1379,node1381,node1399,node1400,node1404,node1411,node1459,node1600,node1602,node1604,node1605,node1607,node1612,node1616,node1618,node1619,node1622,node1623,node1625,node1632,node1700,node1704,node1705,node1801,node1902,node1915,node1916,node1918,node1922,node1928,node2003,node2005,node2006,node2007,node2009,node2020,node2103,node2104,node2300,node2301,node2413,node2428,node2515,node2517,node2603,node2604,node2605,node2608,node2612,node2615,node2616,node2618,node2623,node2625,node2633,node2634,node2635,node2705,node2806,node3103,node3105,node3108,node3207,node3308,node3310,node3311,node3802,node4200,node4407
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_train_only/logs/%x_%A_%a.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export QNZ_WORK="/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qnz_noise_v3_to_work"
cd "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_train_only"
TASK_SETS=("20,21" "22,23" "24,25" "26,27" "28,29" "50,51" "52,53" "54,55" "56,57" "58,59")
T="${TASK_SETS[$SLURM_ARRAY_TASK_ID]}"
echo "array=$SLURM_ARRAY_TASK_ID tasks=$T job=$SLURM_JOB_ID host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
"/orcd/pool/005/sebasmos/envs/qml-medimage-aer/bin/python" -u nz_to_run.py --tasks "$T" --threads 16 --out "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_noise_v3_train_only/parts" --work-dir "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/qnz_noise_v3_to_work"
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
