#!/bin/bash
#SBATCH --job-name=H_probe_timm
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --constraint=rocky8
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings/logs/probe_timm_%j.out
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
export HF_HOME=/orcd/pool/006/lceli_shared/models/hf HF_HUB_CACHE=/orcd/pool/006/lceli_shared/models/hf/hub
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with access to the gated dataset}"
export OMP_NUM_THREADS=16
cd $W
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
python -c "import timm, torchvision; print('timm', timm.__version__, 'torchvision', torchvision.__version__)"
python -u scripts/probe_timm_vit32.py --seed ${SEED:-0} --n 64 2>&1 | grep -v "Warning\|warn"
echo "end=$(date)"
