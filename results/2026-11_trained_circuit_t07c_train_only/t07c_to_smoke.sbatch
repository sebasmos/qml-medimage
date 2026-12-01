#!/bin/bash
#SBATCH --job-name=QTC_smoke
#SBATCH --partition=mit_quicktest,mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07c_to_private/logs/%x_%j.log
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07c_train_only
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export T07C_ROOT=$REPO/work/t07c_to_private/smoke/root
export T07C_PRIV=$REPO/work/t07c_to_private/smoke/priv
export T07C_S1_SEEDS=17
export T07C_S2_SEEDS=17
mkdir -p "$T07C_ROOT" "$T07C_PRIV"
cd "$D"
echo "smoke job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
$PY -u t07c_to_run.py selftest
for G in 0.05 0.2 0.8; do
  $PY -u t07c_to_run.py stage1 --model rad-dino --q 4 --seed 17 --gain "$G"
  $PY -u t07c_to_run.py stage1 --model medsiglip-448-v2 --q 4 --seed 17 --gain "$G"
done
$PY -u t07c_to_aggregate.py stage1
$PY -u t07c_to_run.py stage2 --model rad-dino --q 4 --seed 17
$PY -u t07c_to_run.py stage2 --model medsiglip-448-v2 --q 4 --seed 17
$PY -u t07c_to_run.py timing --model rad-dino --q 64
echo "smoke end=$(date)"
