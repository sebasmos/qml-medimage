#!/bin/bash
#SBATCH --job-name=QFDP_t2a
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --array=0-71
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_disjoint_pool/logs/%x_%A_%a.log
# Tier 2a production array (72 tasks, 720 units total: 2 preps x 2 maps x 2 encoders x 5 q x 18 disjoint subsets).
# Resumable: completed units in parts/ are skipped on --requeue.
# Submit from clone root:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_favourable_regime_disjoint_pool/fdp_array.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_favourable_regime_disjoint_pool/fdp_run.py --task "$SLURM_ARRAY_TASK_ID" --n_jobs "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
