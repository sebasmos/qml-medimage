#!/bin/bash
#SBATCH --job-name=QCP_run
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --array=0-49
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp/logs/%x_%A_%a.out
# Perceptron with a grid widened in stages on the 200 units of the engineered-label lead of bsp_r2, post hoc: one task =
# four units, every stage of stage_grids.json that is not finished for them; see RUNBOOK.md. Submitted once per round
# (stages 0 and 1, then stage 2, then stage 3). Finished stages are skipped and stored fits are reused.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPYCACHEPREFIX=/tmp/qcp_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u qcp_run.py --index "$SLURM_ARRAY_TASK_ID" --n_jobs 16
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
