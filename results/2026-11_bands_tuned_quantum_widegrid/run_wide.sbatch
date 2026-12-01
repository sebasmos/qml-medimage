#!/bin/bash
# Wide-grid band array: worker T of 60 runs its fixed share (item index % 60 == T) of the 660 (encoder, q, seed)
# items, both preprocessing arms, largest q first; resumable per unit.
# Submit from the clone root:  sbatch results/2026-11_bands_tuned_quantum_widegrid/run_wide.sbatch
#SBATCH --job-name=QE6_wide
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-59
#SBATCH --output=/orcd/pool/005/sebasmos/qe6_bands_widegrid/logs/%x_%A_%a.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONPYCACHEPREFIX=/tmp/qe6_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, see RUNBOOK amendment 2
echo "task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
$PY -u results/2026-11_bands_tuned_quantum_widegrid/run.py worker --index "$SLURM_ARRAY_TASK_ID" --of "${QE6_OF:-60}" --n_jobs 8
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
