#!/bin/bash
#SBATCH --job-name=K_medgemma
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801,node5101
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/logs/medgemma_%x_%j.out
# Worker loop: one GPU job extracts a list of seeds one after the other (resumable through done.json).
# usage: sbatch -p mit_normal_gpu --gres=gpu:l40s:1 --export=ALL,SEEDS="0 1 2 3 4",LIMIT=0 --job-name=K_medgemma_a extract_medgemma.sbatch
set -u
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate $ENV
NV=$(ls -d $ENV/lib/python3*/site-packages/nvidia | head -1)
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")$ENV/lib:${LD_LIBRARY_PATH:-}
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID seeds=$SEEDS limit=${LIMIT:-0} $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /home/sebasmos/orcd/pool/code/quantum/_baselines_branch_worktree
for s in $SEEDS; do
  python -u scripts/extraction/extract_embeddings.py --encoder medgemma-4b-it --seed $s --batch ${BATCH:-16} --limit ${LIMIT:-0} $( [ -n "${OUTROOT:-}" ] && echo --out-root $OUTROOT ) 2>&1 | grep -v "UNEXPECTED\|Loading weights\|^Key \|^---\|^$\|Notes:\|can be ignored\|LOAD REPORT"
  echo "seed $s rc=${PIPESTATUS[0]} $(date)"
done
