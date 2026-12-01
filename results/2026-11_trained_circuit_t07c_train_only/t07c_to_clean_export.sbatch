#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07c_to_clean_export/logs/%x_%j.log
set -euo pipefail
export PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
export PYTHONPATH="$EXPORT_DIR"
export T07C_ROOT="$CE_ROOT"
export T07C_PRIV="$CE_PRIV"
mkdir -p "$CE_ROOT/parts_stage2" "$CE_PRIV/ckpt" "$CE_PRIV/scores"
cd "$EXPORT_DIR/results/2026-11_trained_circuit_t07c_train_only"
echo "ce job=$SLURM_JOB_ID host=$(hostname) start=$(date) export=$EXPORT_DIR models=$MODELS qs=$QS"
run_one() {
  M=$1
  Q=$2
  $PY -u t07c_to_run.py stage2 --model "$M" --q "$Q" --seed 0 --assert-export-root "$EXPORT_DIR"
}
export -f run_one
export EXPORT_DIR
PAIRS=""
for M in $MODELS; do
  for Q in $QS; do
    PAIRS+="$M $Q"$'\n'
  done
done
printf "%s" "$PAIRS" | xargs -P "${NPAR:-2}" -n 2 bash -c 'run_one "$1" "$2"' _
echo "ce end=$(date)"
