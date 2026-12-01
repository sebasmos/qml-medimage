#!/bin/bash
#SBATCH --job-name=J_downstream
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --constraint=rocky8
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19/logs/downstream_%j.out
# validation (vs stored seed 0) + downstream F1 (seeds 1-9, q 4/8/16) on CPU; env qml-medimage as in H's downstream jobs
set -u
W=/home/sebasmos/orcd/pool/code/quantum/experiments/J_reextract_medsiglip_1to19
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
cd $W
python -u scripts/validate.py > logs/validate.log 2>&1; echo "validate rc=$?"
python -u scripts/downstream.py --seeds ${SEEDS:-1,2,3,4,5,6,7,8,9} --qs 4,8,16 --out downstream.csv
echo "downstream rc=$? end=$(date)"
