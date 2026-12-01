#!/bin/bash
#SBATCH --job-name=K_scq_mg
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/logs/screen_mg_%x_%j.out
# Worker loop: screens SET at every q of QS one after the other (resumable per file).
# usage: sbatch --export=ALL,SET=medgemma-4b-it-lm,QS="8 4 16" --job-name=K_scq_mg_lm screen_q_medgemma.sbatch
set -u
: "${SET:?}"; : "${QS:?}"
W=/home/sebasmos/orcd/pool/code/quantum/_baselines_branch_worktree/results/2026-11_extract
O=/home/sebasmos/orcd/pool/code/quantum/experiments/K_extract_extra_encoders/screen/$SET
mkdir -p $O
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate qml-medimage
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) job=$SLURM_JOB_ID set=$SET qs=$QS $(date)"
cd $W
for q in $QS; do
  python -u _scripts/screen.py --set $SET --seeds ${SEEDS:-0-9} --qs $q --out $O/screen_q${q}.csv
  echo "q=$q rc=$? $(date)"
done
