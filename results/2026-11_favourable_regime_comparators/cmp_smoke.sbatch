#!/bin/bash
#SBATCH --job-name=QCM_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-4
#SBATCH --output=/orcd/pool/005/sebasmos/qcm_comparators_work/smoke/logs/%x_%A_%a.out
# Smoke test: five units, output outside the results folder and not used in any result; see RUNBOOK.md (disclosure).
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 CMP_VERBOSE=1
export PYTHONPYCACHEPREFIX=/tmp/qcm_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
UNITS=("rad-dino 4 0" "medsiglip-448 8 0" "medsiglip-448 16 0" "rad-dino 16 10" "medsiglip-448 11 15")
set -- ${UNITS[$SLURM_ARRAY_TASK_ID]}
echo "task=$SLURM_ARRAY_TASK_ID unit=$1 q=$2 seed=$3 host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then $PY -u cmp_run.py --selftest || exit 1; fi
$PY -u cmp_run.py --model "$1" --q "$2" --seeds "$3-$3" --n_jobs 16 --out /orcd/pool/005/sebasmos/qcm_comparators_work/smoke/parts
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
