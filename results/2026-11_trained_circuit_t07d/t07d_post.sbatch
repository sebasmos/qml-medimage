#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --job-name=QE3_agg
#SBATCH --output=/orcd/pool/005/sebasmos/qml_t07d_private/logs/%x_%j.log
# T07d aggregation (no git here): both readings and the independent recomputation.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07d
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd $D || exit 2
# compiled Python files go to a folder on the node, not to the __pycache__ folders of the shared tree (RUNBOOK amendment 3)
export PYTHONPYCACHEPREFIX=/tmp/qe3_pyc_${SLURM_JOB_ID:-x}
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date)"
$PY -u aggregate_t07d.py stageA stageB && $PY -u verify_t07d.py
RC=$?
echo "end=$(date) rc=$RC"
exit $RC
