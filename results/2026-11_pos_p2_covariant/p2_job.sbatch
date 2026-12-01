#!/bin/bash
#SBATCH --job-name=QP2_job
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
# RUNBOOK.md.  usage: p2_job.sbatch smoke | prod   (submit lines in REPRODUCE.md; CPU only; exact state vectors of 12 qubits)
set -u
QE=/orcd/pool/005/sebasmos/envs/qml-embed/bin/python
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32 PYTHONUNBUFFERED=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p2_covariant
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) mode=$1 cpu=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
rc=0
[ -f /orcd/pool/005/sebasmos/p2_covariant/feats.npz ] || $QE p2_cohort.py || exit 1
if [ "$1" = "smoke" ]; then
  $QE p2_gate.py --smoke; rc=$?
elif [ "$1" = "prod" ]; then
  $QE p2_gate.py; rc=$?
else
  echo "usage: smoke|prod"; rc=2
fi
echo "rc=$rc end=$(date)"
exit $rc
