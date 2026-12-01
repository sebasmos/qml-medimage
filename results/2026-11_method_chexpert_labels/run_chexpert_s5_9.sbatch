#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=g2_chexpert
#SBATCH --array=0-26%9
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_g2/results/2026-11_method_chexpert_labels/logs/g2b_%A_%a.log
# Amendment 1: seeds 5-9.
# tasks 0-17 : main grid, (encoder, q, label group) = (T/6, (T/2)%3, T%2)
# tasks 18-26: permuted-label null, (encoder, q) = (U/3, U%3), both label groups
cd /home/sebasmos/orcd/pool/code/quantum/_wt_g2
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
MODELS=(medsiglip-448-v2 rad-dino xraysiglip); QS=(4 8 16)
T=$SLURM_ARRAY_TASK_ID
R=results/2026-11_method_chexpert_labels/run.py
echo "task=$T host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD)"
if [ $T -lt 18 ]; then
  python -u $R compute --model ${MODELS[$((T/6))]} --q ${QS[$(((T/2)%3))]} --group $((T%2)) --n_jobs 8 --seeds 5-9 --out results/2026-11_method_chexpert_labels/parts_s5_9
  RC=$?
else
  U=$((T-18))
  python -u $R compute --null --model ${MODELS[$((U/3))]} --q ${QS[$((U%3))]} --group 0 --n_jobs 8 --seeds 5-9 --out results/2026-11_method_chexpert_labels/parts_null_s5_9 && \
  python -u $R compute --null --model ${MODELS[$((U/3))]} --q ${QS[$((U%3))]} --group 1 --n_jobs 8 --seeds 5-9 --out results/2026-11_method_chexpert_labels/parts_null_s5_9
  RC=$?
fi
echo "exit=$RC end=$(date)"
exit $RC
