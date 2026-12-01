#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=noise_kern_v2
#SBATCH --array=0-47
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/_wt_step5/results/2026-11_noise_v2/logs/noise_kern_v2_%A_%a.log
cd /home/sebasmos/orcd/pool/code/quantum/_wt_step5
module load miniforge/24.3.0-0
conda activate /home/sebasmos/orcd/pool/envs/qml-medimage-aer
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date)"
QS=(4 6); SEEDS=(0 1 2); VARS=(shots noisy); NCH=4
T=$SLURM_ARRAY_TASK_ID
CH=$((T % NCH)); T=$((T / NCH))
V=${VARS[$((T % 2))]}; T=$((T / 2))
S=${SEEDS[$((T % 3))]}; T=$((T / 3))
Q=${QS[$T]}
python -u results/2026-11_noise_v2/run.py --mode kernel --q $Q --seed $S --variant $V --chunk $CH --n-chunks $NCH --threads 8 --batch 2000
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
