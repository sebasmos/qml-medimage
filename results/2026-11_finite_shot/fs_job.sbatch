#!/bin/bash
#SBATCH --job-name=QFS_shots
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-31
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot/logs/%x_%A_%a.log
# Finite-shot arm, CPU only. fs_run.py tasks 0 to 119 = one (encoder, cell, seed) each (arm S),
# tasks 120 to 127 = one (encoder, q) each (arm C). Array job j runs the tasks T with T mod STRIDE = j
# one after the other (RUNBOOK amendment 2: 32 jobs instead of 128, the account was near its job
# submit limit). A finished task is skipped by fs_run.py, so a requeued job resumes.
# TASKS (optional, space separated) overrides the task list; EXTRA (optional) is passed to fs_run.py,
# for example --export=ALL,TASKS="0 30 40 120",EXTRA=--smoke with --array=0.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
STRIDE=32
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
LIST=${TASKS:-$(seq "$SLURM_ARRAY_TASK_ID" $STRIDE 127)}
echo "array_task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) tasks=$(echo $LIST)"
FAIL=0
for T in $LIST; do
  "$PY" -u results/2026-11_finite_shot/fs_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" ${EXTRA:-} || { echo "task $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
