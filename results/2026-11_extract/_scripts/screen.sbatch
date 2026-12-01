#!/bin/bash
#SBATCH --job-name=K_screen
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/logs/screen_%x_%j.out
# usage: sbatch --export=ALL,SET=<set name of scripts/screen.py> --job-name=K_scr_<set> screen.sbatch
# CPU only (exact statevector kernels of qml_exact). Resumable: screen.py appends to an existing CSV.
set -u
: "${SET:?set SET}"
W=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID set=$SET start=$(date)"
cd $W
python -u scripts/screen.py --set $SET --seeds ${SEEDS:-0-9} --qs ${QS:-4,8,16} --out $W/screen/$SET/screen.csv
echo "rc=$? end=$(date)"
