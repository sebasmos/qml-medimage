#!/bin/bash
#SBATCH --job-name=F4_worker
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4/logs/%x_%j.out
# submit: sbatch --job-name=F4_pilot --partition=mit_preemptable --gres=gpu:l40s:1 f4_job.sbatch pilot     (then the same with: worker)
set -u
source /etc/profile.d/modules.sh 2>/dev/null
module load miniforge/24.3.0-0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 S9_THREADS=${S9_THREADS:-6}
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date)"
conda activate /home/sebasmos/orcd/pool/envs/qml-embed
python -u f4_run.py "$@"
echo "rc=$? end=$(date)"
