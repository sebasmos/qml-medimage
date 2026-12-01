#!/bin/bash
#SBATCH --job-name=QP3_gate
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p3_residual/logs/%x_%A_%a.out
# RUNBOOK.md.  usage (submit lines in REPRODUCE.md; CPU only; exact state vectors of 12 qubits):
#   sbatch --job-name=QP3_cohort p3_job.sbatch cohort          self-test of the circuits, then the matched cohorts
#   sbatch --job-name=QP3_smoke  p3_job.sbatch smoke           task 0 on 150 + 150 pairs with reduced grids (not a result)
#   sbatch --job-name=QP3_gate --array=0-N p3_job.sbatch prod  one task per encoder and finding
#   sbatch --job-name=QP3_agg p3_job.sbatch agg
set -u
QE=/orcd/pool/005/sebasmos/envs/qml-embed/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p3_residual
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) mode=$1 cpu=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
case "$1" in
  cohort) $QE p3_gate.py selftest && $QE p3_cohort.py; rc=$? ;;
  smoke)  $QE p3_gate.py task --index 0 --smoke; rc=$? ;;
  prod)   $QE p3_gate.py task --index $SLURM_ARRAY_TASK_ID; rc=$? ;;
  agg)    $QE p3_aggregate.py; rc=$? ;;
  *) echo "usage: cohort|smoke|prod|agg"; rc=2 ;;
esac
echo "rc=$rc end=$(date)"
exit $rc
