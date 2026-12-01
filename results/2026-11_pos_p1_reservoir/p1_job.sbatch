#!/bin/bash
#SBATCH --job-name=QP1_job
#SBATCH --partition=mit_normal_gpu,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node2603,node2608,node2609,node4106,node4207
#SBATCH --requeue
# RUNBOOK.md.  usage: p1_job.sbatch smoke | prod   (submit lines in REPRODUCE.md; one GPU, resumable: finished extraction parts are skipped)
set -u
QE=/orcd/pool/005/sebasmos/envs/qml-embed/bin/python
VJ=/home/sebasmos/.conda/envs/vjepa2-312/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_pos_p1_reservoir
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date) mode=$1 gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
rc=0
[ -f /orcd/pool/005/sebasmos/p1_reservoir/cohort.npz ] || $QE p1_cohort.py || exit 1
if [ "$1" = "smoke" ]; then
  $VJ p1_extract.py run 6 && $QE p1_gate.py --smoke --reps r1,r2; rc=$?
elif [ "$1" = "prod" ]; then
  $VJ p1_extract.py run && $VJ p1_extract.py check && $QE p1_gate.py --reps r2,r1; rc=$?
else
  echo "usage: smoke|prod"; rc=2
fi
echo "rc=$rc end=$(date)"
exit $rc
