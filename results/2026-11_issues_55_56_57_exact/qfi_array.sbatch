#!/bin/bash
# Issues 55, 56 and 57 with the design written in each issue (CPU, exact kernels, no GPU). Submit from the clone root:
#   production:  sbatch results/2026-11_issues_55_56_57_exact/qfi_array.sbatch
#   smoke:       sbatch --array=0-3 --time=01:30:00 --job-name=QFI_smoke --export=ALL,MODE=smoke results/2026-11_issues_55_56_57_exact/qfi_array.sbatch
# Task T of the production array: issue = (55, 56, 57)[T / 20], encoder = (T % 20) / 10, seed = T % 10; each task loops over q = 4, 8, 11, 16.
# A unit whose file exists is skipped, so a task can be resubmitted or requeued.
#SBATCH --job-name=QFI_exact
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-59
#SBATCH --output=/orcd/pool/005/sebasmos/qfi_issues_work/logs/%x_%A_%a.log
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
WORK=/orcd/pool/005/sebasmos/qfi_issues_work
cd "$CLONE" || exit 1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPYCACHEPREFIX=/tmp/qfi_pyc_${SLURM_JOB_ID:-$$}
echo "mode=${MODE:-production} task=$SLURM_ARRAY_TASK_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
if [ "${MODE:-production}" = smoke ]; then
  "$PY" -u results/2026-11_issues_55_56_57_exact/run.py --smoke "$SLURM_ARRAY_TASK_ID" --work "$WORK"
else
  "$PY" -u results/2026-11_issues_55_56_57_exact/run.py --task "$SLURM_ARRAY_TASK_ID" --work "$WORK"
fi
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
