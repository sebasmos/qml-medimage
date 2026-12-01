#!/bin/bash
#SBATCH --job-name=QFX_mlx_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/mlp_ext/logs/%x_%j.out
# No fit, no git. Two steps:
#   STEP=cost  sbatch --job-name=QFX_mlx_cost --export=ALL mlx_agg.sbatch   the cost of stage 4 (before the runbook is fixed)
#   STEP=close sbatch --export=ALL mlx_agg.sbatch                           tables of the folder, recount, README, checksums
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp_ext || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
PROFILE=/orcd/pool/005/sebasmos/qfx_controls/mlp_ext/profile
echo "step=$STEP host=$(hostname) start=$(date)"
if [ "$STEP" = cost ]; then
  $PY -u mlx_cost.py --profile "$PROFILE" || { echo "exit=1 cost failed"; exit 1; }
else
  $PY -u mlx_aggregate.py --profile "$PROFILE" || { echo "exit=1 aggregate failed"; exit 1; }
  $PY -u mlx_recount.py || { echo "exit=1 recount failed or disagrees"; exit 1; }
  $PY -u mlx_readme.py || { echo "exit=1 readme failed"; exit 1; }
  bash mlx_checksums.sh
fi
echo "exit=0 end=$(date)"
