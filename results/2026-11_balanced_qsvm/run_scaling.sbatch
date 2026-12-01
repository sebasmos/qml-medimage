#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=scal_qsvm
#SBATCH --array=0-32
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_balanced_qsvm/logs/scal_qsvm_%A_%a.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
MODELS=(medsiglip-448 rad-dino vit-patch32-cls); QS=(2 3 4 5 6 8 9 10 11 12 16)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 11))]}; Q=${QS[$((SLURM_ARRAY_TASK_ID % 11))]}
python -u results/2026-11_balanced_qsvm/run.py scaling --model "$MODEL" --q "$Q" --seeds 0-9 --out results/2026-11_balanced_qsvm/parts_scaling
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
