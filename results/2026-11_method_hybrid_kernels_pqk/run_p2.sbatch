#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --job-name=hk_p2
#SBATCH --array=0-23
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk/logs/p2_%A_%a.log
# follow-up C6: two-local projected kernels. task = 4 * (3 * model + q index) + seed block of 5
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
MODELS=(medsiglip-448-v2 rad-dino); QS=(4 8 12)
BLK=$((SLURM_ARRAY_TASK_ID % 4)); CELL=$((SLURM_ARRAY_TASK_ID / 4))
MODEL=${MODELS[$((CELL / 3))]}; Q=${QS[$((CELL % 3))]}; S0=$((BLK * 5)); S1=$((S0 + 4))
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) model=$MODEL q=$Q seeds=$S0-$S1"
python -u run_pqk2.py compute --model "$MODEL" --q "$Q" --seeds $S0-$S1 --out parts_p2
echo "exit=$? end=$(date)"
