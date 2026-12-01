#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=kgeom
#SBATCH --array=0-32
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_kernel_geometry/logs/kgeom_%A_%a.log
# index -> (model, q), model-major: 0-10 medsiglip-448, 11-21 rad-dino, 22-32 vit-patch32-cls;
# q order 2,3,4,5,6,8,9,10,11,12,16 (see kernel_geometry_multiseed.py MODEL_LIST / Q_LIST)
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "index=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u results/2026-11_kernel_geometry/kernel_geometry_multiseed.py --index "$SLURM_ARRAY_TASK_ID" --seeds 0-9 \
  --out results/2026-11_kernel_geometry/parts
echo "exit=$? end=$(date)"
