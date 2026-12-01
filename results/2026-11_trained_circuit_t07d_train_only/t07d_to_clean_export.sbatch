#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07d_to_clean_export/logs/%x_%j.log
set -euo pipefail
export PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
T=${THREADS:-2}
export OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export PYTHONPATH="$EXPORT_DIR"
export T07D_ROOT="$CE_ROOT"
export T07D_PRIV="$CE_PRIV"
export T07D_SRC="$PROD_T07C_PRIV"
export T07D_SEL="$EXPORT_DIR/results/2026-11_trained_circuit_t07c_train_only/selection.json"
mkdir -p "$CE_ROOT/parts_stageA" "$CE_ROOT/parts_stageB" "$CE_PRIV/ckpt" "$CE_PRIV/scores"
cd "$EXPORT_DIR/results/2026-11_trained_circuit_t07d_train_only"
echo "ce job=$SLURM_JOB_ID host=$(hostname) start=$(date) export=$EXPORT_DIR models=$MODELS qs=$QS par=${PAR:-0}"
run_one() {
  M=$1
  Q=$2
  $PY -u t07d_to_run.py stageA --model "$M" --q "$Q" --seed 0 --par "${PAR:-0}" --assert-export-root "$EXPORT_DIR"
  $PY -u t07d_to_run.py stageB --model "$M" --q "$Q" --seed 0 --kernel both --par "${PAR:-0}" --assert-export-root "$EXPORT_DIR"
}
export -f run_one
export EXPORT_DIR PAR
PAIRS=""
for M in $MODELS; do
  for Q in $QS; do
    PAIRS+="$M $Q"$'\n'
  done
done
printf "%s" "$PAIRS" | xargs -P "${NPAR:-2}" -n 2 bash -c 'run_one "$1" "$2"' _
echo "ce end=$(date)"
