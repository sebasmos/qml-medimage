#!/bin/bash
#SBATCH --job-name=elixr_verify
#SBATCH --partition=mit_preemptable,mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --constraint=rocky8
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/verify_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_elixr_coreset_repro/logs/verify_%j.err
# Submit from repository root:
#   B200="node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1"
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt),$B200" results/2026-11_elixr_coreset_repro/elixr_verify.sbatch

set -u
REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_elixr_coreset_repro"
TF_ENV="$REPO/work/elixr_maps/tf_venv"
mkdir -p "$DIR/logs" "$DIR/parts"

NV=$(ls -d "$TF_ENV"/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d "$NV"/*/lib | tr "\n" ":")"${LD_LIBRARY_PATH:-}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$NV/cuda_nvcc"
export HF_HOME="/orcd/pool/006/lceli_shared/models/hf"
export HF_HUB_CACHE="/orcd/pool/006/lceli_shared/models/hf/hub"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=2

cd "$DIR" || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$TF_ENV/bin/python" -B -u elixr_extract.py --mode verify --workers 4
RC=$?
echo "exit=$RC done=$(date -Is)"
exit "$RC"
