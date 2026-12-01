#!/bin/bash
#SBATCH --job-name=QFX_mlx_profile
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/mlp_ext/logs/%x_%j.out
# Checks before the runbook of this folder is fixed (no production fit, output outside git, not used in any result):
#   sbatch --job-name=QFX_mlx_smoke   --export=ALL,MODE=smoke,UNITS=<model:q:seed,...>,TAG=<name> mlx_profile.sbatch
#   sbatch --job-name=QFX_mlx_profile --export=ALL,MODE=stage4,UNITS=<model:q:seed>,TAG=<name>   mlx_profile.sbatch
#   sbatch --job-name=QFX_mlx_profile --export=ALL,MODE=largest,UNITS=<model:q:seed>,TAG=<name>  mlx_profile.sbatch
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp_ext || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
OUT=/orcd/pool/005/sebasmos/qfx_controls/mlp_ext/profile
mkdir -p "$OUT"
echo "mode=$MODE units=$UNITS host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
$PY -u mlx_profile.py --mode "$MODE" --units "$UNITS" --out "$OUT/${MODE}_${TAG}.csv" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
