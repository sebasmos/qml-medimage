#!/bin/bash
#SBATCH --job-name=QFX_svc_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/svm_converged/logs/%x_%A_%a.out
# One unit per array task: the three tuned kernel SVMs of the engineered-label lead of bsp_r2 with their stored caps and
# with no iteration cap; see RUNBOOK.md. Submit with
#   MODE=production LIMIT=<seconds> PARTS=/orcd/pool/005/sebasmos/qfx_controls/svm_converged/parts UNITS_FILE=<one model:q:seed per line> \
#     sbatch --array=0-<n-1> --export=ALL svc_unit.sbatch
# A unit that is submitted again (or requeued after a preemption) resumes from its stored fits.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_svm_converged || exit 1
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
U=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$UNITS_FILE")
TMP=/tmp/qfx_svc_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}    # the quantum kernel of the unit, node-local, removed at the end
trap 'rm -rf "$TMP"' EXIT
trap 'rm -rf "$TMP"; exit 143' TERM
N=${SLURM_CPUS_PER_TASK:-16}
echo "task=$SLURM_ARRAY_TASK_ID unit=$U mode=$MODE limit=$LIMIT cpus=$N host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N $PY -u svc_run.py --step build --unit "$U" --tmp "$TMP" --out "$PARTS" || { echo "exit=1 build failed"; exit 1; }
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -u svc_run.py --step fit --unit "$U" --tmp "$TMP" --out "$PARTS" --mode "$MODE" --limit "$LIMIT" --n_jobs "$N"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
