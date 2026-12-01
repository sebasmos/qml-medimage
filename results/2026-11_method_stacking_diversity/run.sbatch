#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=n2_stack
#SBATCH --array=0-7
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n2/results/2026-11_method_stacking_diversity/logs/n2_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n2
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
MODELS=(medsiglip-448-v2 rad-dino); QS=(4 8 11 16)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 4))]}; Q=${QS[$((SLURM_ARRAY_TASK_ID % 4))]}
python -u results/2026-11_method_stacking_diversity/run.py compute --model "$MODEL" --q "$Q" --seeds ${SEEDS:-0-9} --out ${OUT:-results/2026-11_method_stacking_diversity/parts}
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
