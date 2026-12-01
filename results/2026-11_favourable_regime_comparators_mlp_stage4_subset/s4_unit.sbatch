#!/bin/bash
#SBATCH --job-name=QFX_s4_unit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1600,node1605,node3108,node2103,node2104,node2300,node1459,node3508,node1705,node2009,node1632,node2303,node1928
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4/logs/%x_%A_%a.out
# One unit per array task: stage 4 of the perceptron ladder on a unit of the fixed subset; see RUNBOOK.md. Submit with
#   MODE=production UNITS_FILE=<one model:q:seed per line> sbatch --array=0-<n-1> --export=ALL s4_unit.sbatch
# A unit that is submitted again (or requeued after a preemption) resumes from its stored blocks of fits.
# MODE=smoke: UNITS_FILE holds one comma list of units per line. MODE=selftest: one unit per line, output in a test folder.
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp_stage4_subset || exit 1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPYCACHEPREFIX=/tmp/qfx_pyc_${SLURM_JOB_ID}   # bytecode cache on the node, nothing written into the code folders
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
B=/orcd/pool/005/sebasmos/qfx_controls/mlp_stage4
U=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$UNITS_FILE")
echo "task=$SLURM_ARRAY_TASK_ID mode=$MODE unit=$U host=$(hostname) cpu=$(lscpu | grep 'Model name' | sed 's/.*: *//') start=$(date)"
case "$MODE" in
  production) $PY -u s4_run.py --mode production --units "$U" --n_jobs 16 ;;
  smoke)      $PY -u s4_run.py --mode smoke --units "$U" --out_csv $B/smoke/smoke_${SLURM_ARRAY_TASK_ID}.csv ;;
  selftest)   $PY -u s4_run.py --mode selftest --units "$U" --out $B/selftest/parts --n_jobs 16 ;;
  *) echo "unknown mode"; exit 1 ;;
esac
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
