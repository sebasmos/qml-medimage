#!/bin/bash
#SBATCH --job-name=QP4_gate
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p4_bottleneck/logs/%x_%A_%a.out
# RUNBOOK.md.  usage (submit lines in REPRODUCE.md; CPU only; exact state vectors of 10 qubits in torch):
#   sbatch --job-name=QP4_cohort p4_job.sbatch cohort          self-test of the circuit, then the cohorts
#   sbatch --job-name=QP4_smoke  p4_job.sbatch smoke           task 0, 80 rows, one draw, 10 training steps (not a result)
#   sbatch --job-name=QP4_gate --array=0-N p4_job.sbatch prod  one task per encoder and finding (resumable per unit)
#   sbatch --job-name=QP4_agg p4_job.sbatch agg
set -u
QE=/orcd/pool/005/sebasmos/envs/qml-embed/bin/python
export PYTHONPYCACHEPREFIX=/tmp/p4pyc_${USER}_${SLURM_JOB_ID}    # bytecode cache on the node, not on the shared pool (reads of pool .pyc files hung on 14 Nov 2026)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p4_bottleneck
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) mode=$1 cpu=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
case "$1" in
  cohort) $QE p4_gate.py selftest && $QE p4_cohort.py; rc=$? ;;
  smoke)  $QE p4_gate.py task --index 0 --smoke; rc=$? ;;
  prod)   $QE p4_gate.py task --index $SLURM_ARRAY_TASK_ID; rc=$? ;;
  agg)    $QE p4_aggregate.py; rc=$? ;;
  *) echo "usage: cohort|smoke|prod|agg"; rc=2 ;;
esac
echo "rc=$rc end=$(date)"
exit $rc
