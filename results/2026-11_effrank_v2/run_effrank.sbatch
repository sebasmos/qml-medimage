#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=effrank_v2
#SBATCH --array=0-4
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_step5/results/2026-11_effrank_v2/logs/effrank_v2_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_step5
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
QS=(4 6 8 11 16); Q=${QS[$SLURM_ARRAY_TASK_ID]}
python -u results/2026-11_effrank_v2/run.py --q "$Q" --seeds 0-9 --out results/2026-11_effrank_v2
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
