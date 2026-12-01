#!/bin/bash
#SBATCH --job-name=QCP_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp/logs/%x_%A_%a.out
# One unit per array task, for units taken over from a task of qcp_array.sbatch that was cancelled by its job id because
# its node was slow (RUNBOOK amendments). The unit resumes from its stored fits. Submit with
#   sbatch --array=0-<n-1> --export=ALL,UNITS_FILE=<file with one model:q:seed per line> qcp_units.sbatch
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPYCACHEPREFIX=/tmp/qcp_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
U=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$UNITS_FILE")
echo "task=$SLURM_ARRAY_TASK_ID unit=$U host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u qcp_run.py --units "$U" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
