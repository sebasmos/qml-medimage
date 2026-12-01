#!/bin/bash
#SBATCH --job-name=QRD_agg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_agg_%j.log
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_agg_%j.log
set -uo pipefail

REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_repro_determinism_check"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
mkdir -p "$DIR/logs"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git -C "$REPO" rev-parse --short HEAD)"
"$PY" -B -u "$DIR/rd_aggregate.py"
RC=$?
echo "exit=$RC end=$(date -Is)"
exit $RC
