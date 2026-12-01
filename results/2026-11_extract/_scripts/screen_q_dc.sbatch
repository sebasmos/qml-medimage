#!/bin/bash
#SBATCH --job-name=K_dc_scr
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/logs/screen_q_%x_%j.out
# usage: sbatch --export=ALL,SET=<set>,Q=<qubits> --job-name=K_scq_<set>_<q> screen_q.sbatch   (one job per set and qubit count, resumable)
set -u
: "${SET:?set SET}"; : "${Q:?set Q}"
W=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
conda activate qml-medimage
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID set=$SET q=$Q start=$(date)"
cd $W
python -u scripts/screen_dc.py --set $SET --seeds ${SEEDS:-0-9} --qs $Q --out $W/screen_device_check/$SET/screen_q${Q}.csv
echo "rc=$? end=$(date)"
