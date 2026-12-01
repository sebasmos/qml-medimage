#!/bin/bash
#SBATCH --job-name=QECN_worker
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459,node1618,node4407,node2301,node2003,node2006,node1602,node1928,node1632,node2618,node2009,node2635,node1902,node1705,node3207,node2623,node2605,node2608,node2633,node1612,node1619,node2007,node3105,node1616,node1622,node3103,node1404,node1300,node1301,node1312,node1918,node1704,node1623,node1625,node1607,node2517,node3311,node1292,node1604,node1381,node1379,node1363,node2515,node2020,node1310,node2604,node2615,node3800,node1399,node1400,node2603,node2609,node2616,node2634,node2806,node4106,node4207
#SBATCH --output=/orcd/scratch/orcd/011/sebasmos/qml_scratch/echo_cross_node/logs/%x_%A_%a.out
#SBATCH --error=/orcd/scratch/orcd/011/sebasmos/qml_scratch/echo_cross_node/logs/%x_%A_%a.out
set -euo pipefail

ENVP=/home/sebasmos/orcd/pool/envs/qml-embed
export PATH=$ENVP/bin:$PATH CONDA_PREFIX=$ENVP PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 S9_THREADS=6
ARM="${ECN_ARM:?ECN_ARM required}"
NSHARDS="${ECN_NSHARDS:-8}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"

cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_echo_cross_node_check
echo "host=$(hostname) job=$SLURM_JOB_ID shard=$SHARD/$NSHARDS arm=$ARM start=$(date -Is)"
$ENVP/bin/python -u ecn_run.py worker --arm "$ARM" --shard-idx "$SHARD" --num-shards "$NSHARDS"
echo "end=$(date -Is)"
