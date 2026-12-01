#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=cls_base
#SBATCH --array=0-29
#SBATCH --output=/home/sebasmos/orcd/pool/code/QML-MedImage/results/2026-11_baselines/logs/cls_base_%A_%a.log
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
MODELS=(medsiglip-448 rad-dino vit-patch32-cls); MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 10))]}; SEED=$((SLURM_ARRAY_TASK_ID % 10))
python -u results/2026-11_baselines/run.py --model "$MODEL" --seed "$SEED" --qubits 2,3,4,5,6,8,9,10,11,12,16 --output_dir results/2026-11_baselines/parts --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
