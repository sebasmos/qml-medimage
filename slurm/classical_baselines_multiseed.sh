#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=cls_base
#SBATCH --array=0-29
#SBATCH --output=results/2026-11_baselines/logs/baselines_%A_%a.log
#SBATCH --error=results/2026-11_baselines/logs/baselines_%A_%a.log
###############################################################################
# Classical baselines (balanced linear SVM, balanced logreg, CV-tuned RBF SVM,
# HistGradientBoosting, full-embedding linear ceiling) on the QSVM Tier-1 grid.
# Array task = one model x one seed; 3 models x 10 seeds = 30 tasks.
#   sbatch --parsable slurm/classical_baselines_multiseed.sh
###############################################################################
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
MODELS=(medsiglip-448 rad-dino vit-patch32-cls)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 10))]}
SEED=$((SLURM_ARRAY_TASK_ID % 10))
echo "=== classical baselines ${MODEL} seed ${SEED} job ${SLURM_JOB_ID} on $(hostname) $(date) ==="
python -u scripts/classical_baselines_multiseed.py \
    --model "$MODEL" --seed "$SEED" \
    --qubits "2,3,4,5,6,8,9,10,11,12,16" \
    --output_dir results/2026-11_baselines/parts \
    --n_jobs "$SLURM_CPUS_PER_TASK"
echo "=== exit $? $(date) ==="
