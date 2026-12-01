#!/bin/bash
#SBATCH --job-name=O3_prod
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --array=0-10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o3_patient_intervals/logs/o3_prod_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/o3_patient_intervals/logs/o3_prod_%A_%a.err

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
TAGS=(t07c_to t07d_to hybrid_b_c13 hybrid_l56_t07b echo_10splits pool_s5_s6 p4_bottleneck bands_tunedq bands_widegrid_ab bands_2rep_ins_find bands_pool_x8)
SID=${SLURM_ARRAY_TASK_ID}
TAG=${TAGS[$SID]}
OUT=$(printf "%s/results/2026-11_patient_intervals_o3/parts/shard_%02d_%s.csv" "$REPO" "$SID" "$TAG")

cd "$REPO"
$PY -B -W error::SyntaxWarning results/2026-11_patient_intervals_o3/o3_run_shard.py \
  --shard "$SID" \
  --repo-root "$REPO" \
  --work-root "$REPO/work" \
  --out-csv "$OUT"
