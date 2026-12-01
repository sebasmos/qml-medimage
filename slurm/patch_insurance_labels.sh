#!/bin/bash
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=patch_ins
#SBATCH --output=slurm/logs/patch_insurance_%j.log
#SBATCH --error=slurm/logs/patch_insurance_%j.log
# Re-apply scripts/patch_insurance_labels.py to the freshly downloaded HF copy
# (medsiglip + vit seeds 1-19 are uploaded without insurance columns). Idempotent.
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OPENBLAS_NUM_THREADS=4
echo "=== patch start $(date) on $(hostname) ==="
python -u scripts/patch_insurance_labels.py
echo "=== exit $? $(date) ==="
