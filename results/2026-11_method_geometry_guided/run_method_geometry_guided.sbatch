#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=s2_geom
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_s2/results/2026-11_method_geometry_guided/logs/s2_geom_%A_%a.log
# usage: sbatch --array=0-99 run_method_geometry_guided.sbatch   (task index -> (q, encoder, seed), q = 16 first)
cd ~/orcd/pool/code/quantum/_wt_s2
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
python -u results/2026-11_method_geometry_guided/run.py compute --index "$SLURM_ARRAY_TASK_ID" --out results/2026-11_method_geometry_guided/parts
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
