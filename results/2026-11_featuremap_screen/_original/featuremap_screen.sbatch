#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=fmap_screen
#SBATCH --array=0-119
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_featuremap_screen/logs/fmap_%A_%a.log
# One task = one (model, map variant, q), seeds 0-2 inside.
# index -> model-major (0-59 medsiglip-448, 60-119 rad-dino), then variant (12), then q in (4 6 8 11 16).
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) attempt=${SLURM_RESTART_COUNT:-0}"
python -u results/2026-11_featuremap_screen/featuremap_screen.py --index "$SLURM_ARRAY_TASK_ID" --seeds 0-2 \
    --out results/2026-11_featuremap_screen/parts
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
