#!/bin/bash
#SBATCH --job-name=QSEC_fsl
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-19
#SBATCH --output=/orcd/pool/005/sebasmos/qsec_runs/finite_shot_large_q/logs/%x_%A_%a.log
# Finite-shot sweep above 64 qubits, CPU only.  Array index j = 10 * encoder + seed; the job runs the five
# new cells (q 96, 128, 256, 512, full, bandwidth rule) of that encoder and seed one after the other:
# fsl_run.py tasks T = 110 * encoder + 10 * cell + seed, cell 6 to 10.  A finished task is skipped by the
# stored worker, so a requeued job resumes.  CPU count, memory and thread settings are those of
# results/2026-11_finite_shot/fs_job.sbatch.
# TASKS (optional, space separated) overrides the task list; EXTRA (optional) is passed to fsl_run.py.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
J=$SLURM_ARRAY_TASK_ID
E=$((J / 10)); S=$((J % 10))
LIST=${TASKS:-$(for c in 6 7 8 9 10; do echo $((110 * E + 10 * c + S)); done)}
echo "array_task=$J job=$SLURM_JOB_ID host=$(hostname) cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) start=$(date) commit=$(git rev-parse --short HEAD) tasks=$(echo $LIST)"
FAIL=0
for T in $LIST; do
  "$PY" -u results/2026-11_finite_shot_large_q/fsl_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" ${EXTRA:-} || { echo "task $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
