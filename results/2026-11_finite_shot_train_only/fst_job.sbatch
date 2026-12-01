#!/bin/bash
#SBATCH --job-name=QFT_shots
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-31
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_finite_shot_train_only/logs/%x_%A_%a.log
# Finite-shot sweep with training-only rescaling, CPU only. fst_run.py units 0 to 119 = one (encoder, cell,
# seed) each. Array job j runs the units T with T mod 32 = j one after the other. A finished unit is skipped
# by the stored run_s, so a requeued job resumes.
# Submit from the clone root, with the node list on the command line (a wrapped or exported script does not
# read an --exclude line reliably):
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_finite_shot_train_only/fst_job.sbatch
# TASKS (optional, space separated) overrides the unit list; EXTRA (optional) is passed to fst_run.py.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
STRIDE=32
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
LIST=${TASKS:-$(seq "$SLURM_ARRAY_TASK_ID" $STRIDE 119)}
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD) units=$(echo $LIST)"
FAIL=0
for T in $LIST; do
  "$PY" -u results/2026-11_finite_shot_train_only/fst_run.py --task "$T" --n_jobs "$SLURM_CPUS_PER_TASK" ${EXTRA:-} || { echo "unit $T FAILED"; FAIL=1; }
done
echo "exit=$FAIL end=$(date)"
exit $FAIL
