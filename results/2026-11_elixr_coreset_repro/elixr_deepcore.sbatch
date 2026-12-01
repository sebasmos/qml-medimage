#!/bin/bash
#SBATCH --job-name=elixr_dc
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-7
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/dc_%A_%a.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/dc_%A_%a.err
# Conditional Step 3 DeepCore 20-seed selection for Type 9 (GradMatch) and Type 11 (Uncertainty).
# Tasks 0-3: GradMatch seeds 0-4, 5-9, 10-14, 15-19; Tasks 4-7: Uncertainty seeds 0-4, 5-9, 10-14, 15-19.
# Submit from repository root:
#   B200="node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1"
#   sbatch --export=ALL,ARM=fixed_split_42 --exclude="$(cat work/qrp_candidates/exclude_nodes.txt),$B200" results/2026-11_elixr_coreset_repro/elixr_deepcore.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
PT_ENV="/orcd/pool/005/sebasmos/envs/qml-embed"
mkdir -p "$DIR/logs" "$DIR/parts"

NV=$(ls -d "$PT_ENV"/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d "$NV"/*/lib | tr "\n" ":")"$PT_ENV/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

ARM_NAME="${ARM:-fixed_split_42}"
METHODS=("GradMatch" "GradMatch" "GradMatch" "GradMatch" "Uncertainty" "Uncertainty" "Uncertainty" "Uncertainty")
SEED_GROUPS=("0,1,2,3,4" "5,6,7,8,9" "10,11,12,13,14" "15,16,17,18,19" "0,1,2,3,4" "5,6,7,8,9" "10,11,12,13,14" "15,16,17,18,19")
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"
SEEDS="${SEED_GROUPS[$SLURM_ARRAY_TASK_ID]}"

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID task=$SLURM_ARRAY_TASK_ID arm=$ARM_NAME method=$METHOD seeds=$SEEDS host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PT_ENV/bin/python" -B -u elixr_deepcore.py --arm "$ARM_NAME" --method "$METHOD" --seeds "$SEEDS" --fraction 0.08
RC=$?
echo "exit=$RC done=$(date -Is)"
exit "$RC"
