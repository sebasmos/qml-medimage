#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --job-name=q2sar
#SBATCH --array=0-69%40
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication/logs/q2sar_%A_%a.log
# one line of tasks.tsv per array element: mode q angle leak first_seed last_seed
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_q2sar_replication
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
read MODE Q ANGLE LEAK S0 S1 < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tasks.tsv)
EXTRA=""; [ "$LEAK" = "1" ] && EXTRA="--leak"
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) mode=$MODE q=$Q angle=$ANGLE leak=$LEAK seeds=$S0-$S1"
python -u run_q2sar.py compute --mode $MODE --q $Q --angle $ANGLE $EXTRA --tuned --seeds $S0-$S1 --out parts
echo "exit=$? end=$(date)"
