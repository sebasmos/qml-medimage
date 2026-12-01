#!/bin/bash
#SBATCH --job-name=QP6_job
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411,node1702,node2102,node1300,node2415,node2301,node2104,node2103,node1705,node2300,node1312,node1320,node1321
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/p6_noise_model/logs/%x_%A_%a.log
# RUNBOOK.md. CPU only. MODE=prep: calibration table, checks (validation.md), no data set read.
# MODE=smoke: one reduced task (EXTRA task number). MODE=prod (default): array index = p6_run.py task (0 to 119).
# Finished tasks are skipped, so a requeued task starts again from its beginning and overwrites nothing.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/orcd/pool/005/sebasmos/envs/qml-medimage-aer/bin/python
D=$CLONE/results/2026-11_pos_p6_noise_model
WHEEL=/orcd/pool/005/sebasmos/p6_noise_model/wheel/qiskit_ibm_runtime-0.30.0-py3-none-any.whl
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/qp6_pyc_$USER
echo "mode=${MODE:-prod} array_task=${SLURM_ARRAY_TASK_ID:-} job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK start=$(date) commit=$(git rev-parse --short HEAD) cpu=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)"
case "${MODE:-prod}" in
  prep)  "$PY" -u "$D/p6_calibration.py" "$WHEEL" torino && "$PY" -u "$D/p6_validate.py"; RC=$? ;;
  smoke) "$PY" -u "$D/p6_run.py" --task "${EXTRA:-0}" --smoke; RC=$? ;;
  prod)  "$PY" -u "$D/p6_run.py" --task "$SLURM_ARRAY_TASK_ID"; RC=$? ;;
  agg)   "$PY" -u "$D/p6_aggregate.py"; RC=$? ;;
  *) echo "unknown MODE"; RC=2 ;;
esac
echo "exit=$RC end=$(date)"
exit $RC
