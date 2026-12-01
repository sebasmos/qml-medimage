#!/bin/bash
#SBATCH --job-name=F4_probe_cpu
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4/logs/%x_%j.out
# RUNBOOK_F4.md Amendment 3a: CPU-only timing probe.  submit: sbatch f4_probe_cpu.sbatch
set -u
ENV=/home/sebasmos/orcd/pool/envs/qml-embed
export PATH=$ENV/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 S9_THREADS=6 F4_PROCS=30
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_round8_followups/F4
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) procs=$F4_PROCS"
$ENV/bin/python -u f4_probe_cpu.py
echo "rc=$? end=$(date)"
