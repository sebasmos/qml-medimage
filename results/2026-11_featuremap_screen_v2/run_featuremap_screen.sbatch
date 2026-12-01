#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=fmap_v2
#SBATCH --array=0-119
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_step5/results/2026-11_featuremap_screen_v2/logs/fmap_v2_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_step5
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u results/2026-11_featuremap_screen_v2/run.py --index "$SLURM_ARRAY_TASK_ID" --seeds 0-2 --out results/2026-11_featuremap_screen_v2/parts
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
