#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_sc20
#SBATCH --array=0-11
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/hksc20_%A_%a.log
# Follow-up A, stage 2, seeds 10 to 19: six cells x two seed halves.
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MODELS=(medsiglip-448-v2 rad-dino); QS=(64 128 256); HALF=(10-14 15-19)
CELL=$((SLURM_ARRAY_TASK_ID % 6)); H=$((SLURM_ARRAY_TASK_ID / 6))
MODEL=${MODELS[$((CELL / 3))]}; Q=${QS[$((CELL % 3))]}; SEEDS=${HALF[$H]}
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS"
python -u results/2026-11_method_hybrid_kernels_pqk/run_scale.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --out results/2026-11_method_hybrid_kernels_pqk/parts_scale
echo "exit=$? end=$(date)"
