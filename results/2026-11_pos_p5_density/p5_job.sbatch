#!/bin/bash
#SBATCH --job-name=QP5_gate
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p5_density/logs/%x_%A_%a.out
# RUNBOOK.md.  usage (submit lines in REPRODUCE.md; CPU only; exact state vectors of 12 qubits):
#   sbatch --job-name=QP5_cohort p5_job.sbatch cohort               self-test, then the cohorts
#   sbatch --job-name=QP5_smoke --array=0,6 p5_job.sbatch smoke     one classification and one shift cell, reduced (not a result)
#   sbatch --job-name=QP5_gate --array=0-9 p5_job.sbatch prod       one task per cell
#   sbatch --job-name=QP5_agg p5_job.sbatch agg
set -u
QE=/orcd/pool/005/sebasmos/envs/qml-embed/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p5_density
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) mode=$1 cpu=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
case "$1" in
  cohort) $QE p5_gate.py selftest && $QE p5_cohort.py; rc=$? ;;
  smoke)  $QE p5_gate.py task --index $SLURM_ARRAY_TASK_ID --smoke; rc=$? ;;
  prod)   $QE p5_gate.py task --index $SLURM_ARRAY_TASK_ID; rc=$? ;;
  agg)    $QE p5_aggregate.py; rc=$? ;;
  *) echo "usage: cohort|smoke|prod|agg"; rc=2 ;;
esac
echo "rc=$rc end=$(date)"
exit $rc
