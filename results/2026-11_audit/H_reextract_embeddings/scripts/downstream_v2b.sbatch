#!/bin/bash
#SBATCH --job-name=H_downstream_v2b
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings/logs/downstream_v2b_%j.out
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/H_reextract_embeddings
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd $W
python scripts/compare_embeddings.py > logs/compare_embeddings.log 2>&1; echo "compare rc=$?"
python scripts/downstream.py --seeds 0 --qs 4,8,16 --matched --encoders siglip384 --variants pooler --out downstream_v2b.csv
echo "downstream rc=$? end=$(date)"
