#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=hf_dl_qml
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
###############################################################################
# Restore the gated HF dataset MITCriticalData/qml-mimic-cxr-embeddings onto
# lab storage so slurm/multiseed_*_dt9.sh paths work unchanged.
# Only the three paper encoders are fetched (clip-biomed, 78 GB, is NOT).
# Token is read from the HF_TOKEN environment variable and masked in the log.
###############################################################################
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
TOK="${HF_TOKEN:?set HF_TOKEN to a Hugging Face token with access to the gated dataset}"
export HF_TOKEN="$TOK"
export HF_HUB_ENABLE_HF_TRANSFER=0
LOG="slurm/logs/download_hf_${SLURM_JOB_ID}.log"
exec > >(sed -u "s/$TOK/***/g" >> "$LOG") 2>&1
echo "=== HF download start $(date) on $(hostname) ==="
DEST=/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings
python -u - <<'PY'
import os
from huggingface_hub import snapshot_download
dest = "/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings"
p = snapshot_download(
    repo_id="MITCriticalData/qml-mimic-cxr-embeddings", repo_type="dataset",
    allow_patterns=["medsiglip-448-embeddings/*", "rad-dino-embeddings/*",
                    "vit-base-patch32-224-embeddings/*", "README.md"],
    local_dir=dest, max_workers=4)
print("snapshot at", p)
for m in ["medsiglip-448-embeddings","rad-dino-embeddings","vit-base-patch32-224-embeddings"]:
    n = sum(len(f) for _,_,f in os.walk(os.path.join(dest, m)))
    print(m, "files:", n)
PY
echo "=== done $(date) rc=$? ==="
