#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --job-name=q2sar_fd2
#SBATCH --array=0-39%20
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication/logs/fd2_%A_%a.log
# follow-up design, second part: projected kernel on two-qubit reduced states and the sets built with it (same splits as run_fd.sbatch)
# tasks 0-19 = mode n450_p46, 20-39 = n354_p35; each task 10 splits
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
MODES=(n450_p46 n354_p35); MODE=${MODES[$((SLURM_ARRAY_TASK_ID / 20))]}; B=$((SLURM_ARRAY_TASK_ID % 20)); S0=$((B * 10)); S1=$((S0 + 9))
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) mode=$MODE seeds=$S0-$S1"
[ -f parts_fd/fd2_${MODE}_s${S0}-${S1}.csv ] && { echo "already done"; exit 0; }
python -u run_followup_design.py compute --mode $MODE --seeds $S0-$S1 --extra --out parts_fd
echo "exit=$? end=$(date)"
