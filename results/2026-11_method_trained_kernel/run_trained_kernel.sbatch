#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=s1_trained
#SBATCH --array=0-31%8
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_s1/results/2026-11_method_trained_kernel/logs/s1_%A_%a.log
# tasks 0-5   : main grid q = 4, 8, 11 x {medsiglip-v2, rad-dino}, seeds 0-9 in one task
# tasks 6-25  : main grid q = 16, one seed per task (10 seeds x 2 encoders), ~1 h each
# tasks 26-31 : shuffled-label null, q = 4, 8, 11 x 2 encoders, seeds 0-9
cd /home/sebasmos/orcd/pool/code/quantum/_wt_s1
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
OUT=results/2026-11_method_trained_kernel/parts
MODELS=(medsiglip-v2 rad-dino); QS=(4 8 11)
T=$SLURM_ARRAY_TASK_ID
NULL=""
if [ $T -ge 26 ]; then NULL="--null"; T=$((T-26)); fi
if [ $T -lt 6 ] ; then
  MODEL=${MODELS[$((T / 3))]}; Q=${QS[$((T % 3))]}; SEEDS=0-9
else
  U=$((T-6)); MODEL=${MODELS[$((U / 10))]}; Q=16; SEEDS=$((U % 10))
fi
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) branch=$(git branch --show-current) commit=$(git rev-parse --short HEAD) model=$MODEL q=$Q seeds=$SEEDS null=$NULL"
python -u results/2026-11_method_trained_kernel/run.py compute --model $MODEL --q $Q --seeds $SEEDS $NULL --out $OUT
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
