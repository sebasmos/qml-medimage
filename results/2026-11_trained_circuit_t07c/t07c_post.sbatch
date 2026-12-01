#!/bin/bash
#SBATCH --partition=mit_preemptable,mit_normal
#SBATCH --constraint=rocky8
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qml_t07c_private/logs/%x_%j.log
# T07c aggregation step (no git here). WHAT=stage1 writes selection.json and the stage-1 tables; WHAT=stage2 writes the reading.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_trained_circuit_t07c
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd $D || exit 2
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date) what=$WHAT"
$PY -u aggregate_t07c.py $WHAT
RC=$?
echo "end=$(date) rc=$RC"
exit $RC
