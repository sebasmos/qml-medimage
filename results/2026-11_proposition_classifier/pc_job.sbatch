#!/bin/bash
#SBATCH --job-name=QPC_prop
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --array=0-32
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_proposition_classifier/logs/%x_%A_%a.log
# Proposition 1 at classifier level, CPU only. Array task i = one (encoder, q): i = 11 * encoder + q_index,
# seeds 0 to 9 one after the other. A finished unit (encoder, q, seed) is skipped, so a requeued job resumes.
# Submit from the clone root, with the node list on the command line:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_proposition_classifier/pc_job.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "array_task=$SLURM_ARRAY_TASK_ID job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_proposition_classifier/pc_run.py --index "$SLURM_ARRAY_TASK_ID" --seeds "${SEEDS:-0-9}" \
  --workers "$SLURM_CPUS_PER_TASK" --out results/2026-11_proposition_classifier/parts
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
