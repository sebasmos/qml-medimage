#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=n4_subgroup
#SBATCH --array=0-5
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_n4/results/2026-11_method_subgroup_behaviour/logs/n4_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_n4
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD)"
MODELS=(medsiglip-v2 rad-dino); QS=(4 8 16)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 3))]}; Q=${QS[$((SLURM_ARRAY_TASK_ID % 3))]}
python -u results/2026-11_method_subgroup_behaviour/run.py compute --model "$MODEL" --q "$Q" --seeds 0-9 --out results/2026-11_method_subgroup_behaviour/parts --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
