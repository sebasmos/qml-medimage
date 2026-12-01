#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=noise_asm_v2
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_step5/results/2026-11_noise_v2/logs/noise_asm_v2_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_step5
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
set -e
for Q in 4 6; do for S in 0 1 2; do
  python -u results/2026-11_noise_v2/run.py --mode assemble --q $Q --seed $S --n-chunks 4
done; done
python -u results/2026-11_noise_v2/run.py --mode aggregate --qs 4,6 --seeds 0,1,2
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
