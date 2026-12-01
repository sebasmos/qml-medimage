#!/bin/bash
#SBATCH --job-name=QFX_fp_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459,node3508,node1705,node2009,node1632,node2303,node1928,node2406,node2635,node1375
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/fresh_patients/logs/%x_%A_%a.out
# One unit per array task (a line of UNITS_FILE: "<source> <encoder> <q>", source = draw:<d> or stored:<seed>); the five
# steps of fp_run.py; see RUNBOOK.md. Submit with
#   PARTS=<parts folder> UNITS_FILE=<file> [EXTRA="--mlp_last_pca 1"] sbatch --array=0-<n-1> --export=ALL fp_unit.sbatch
# A unit that is submitted again (or requeued after a preemption) resumes from its stored arms, fits and blocks of fits.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_fresh_patients || exit 1
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
read -r SRC M Q <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$UNITS_FILE")"
TMP=/tmp/qfx_fp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}     # the quantum kernel of the unit, node-local, removed at the end
trap 'rm -rf "$TMP"' EXIT
trap 'rm -rf "$TMP"; exit 143' TERM
N=${SLURM_CPUS_PER_TASK:-16}
A="--source $SRC --model $M --q $Q --tmp $TMP --out $PARTS --n_jobs $N"
echo "task=$SLURM_ARRAY_TASK_ID unit=$SRC $M $Q cpus=$N host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
T="OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N"
env $T $PY -u fp_run.py --step build $A || { echo "exit=1 build failed"; exit 1; }
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u fp_run.py --step svm $A --limit 7200 || { echo "exit=1 svm failed"; exit 1; }
env $T $PY -u fp_run.py --step classical $A || { echo "exit=1 classical failed"; exit 1; }
env $T $PY -u fp_run.py --step mlp $A $EXTRA || { echo "exit=1 mlp failed"; exit 1; }
$PY -u fp_run.py --step collect $A
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
