#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=scale_regime
#SBATCH --array=0-32
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_scale/logs/scale_%A_%a.log
# index -> (model, q), model-major: 0-10 medsiglip-448, 11-21 rad-dino, 22-32 vit-patch32-cls
# q in {20, 24, 28, 32, 48, 64, 96, 128, 256, 512, full}
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u results/2026-11_scale/scale_regime_multiseed.py --index "$SLURM_ARRAY_TASK_ID" \
  --models medsiglip-448,rad-dino,vit-patch32-cls --seeds 0-9 --workers 8 \
  --out results/2026-11_scale/parts
echo "exit=$? end=$(date)"
