#!/bin/bash
#SBATCH --job-name=QP2_diag
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --requeue
# RUNBOOK.md.  amendment A1: sbatch p2_diag.sbatch
set -u
QE=/orcd/pool/005/sebasmos/envs/qml-embed/bin/python
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p2_covariant
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) cpu=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
$QE p2_diag.py; rc=$?
echo "rc=$rc end=$(date)"
exit $rc
