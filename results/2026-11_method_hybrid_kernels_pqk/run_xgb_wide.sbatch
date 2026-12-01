#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_xgbw
#SBATCH --array=0-39
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hkxgbw_%A_%a.log
# Follow-up XGB1 (RUNBOOK.md): XGBoost as one more classical comparator. Task = (encoder, seed): array index 0 to 19 MedSigLIP seeds 0 to 19, 20 to 39 RAD-DINO seeds 0 to 19. Second pass over the wider grid of the RUNBOOK addendum, results in parts_xgb_wide (resumable).
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
MODELS=(medsiglip-448-v2 rad-dino)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 20))]}; SEED=$((SLURM_ARRAY_TASK_ID % 20))
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL seed=$SEED"
python -u run_xgb.py compute --model "$MODEL" --seeds $SEED --grid wide --out parts_xgb_wide
echo "exit=$? end=$(date)"
