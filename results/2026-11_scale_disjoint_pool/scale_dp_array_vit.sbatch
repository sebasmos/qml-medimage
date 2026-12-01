#!/bin/bash
#SBATCH --job-name=QSDP_vit
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=60-89
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_scale_disjoint_pool/logs/%x_%A_%a.log
# Wave 2 production array: 30 tasks (60..89 vit-patch32-cls), 396 unit CSVs in parts/.
# Resumable: completed units in parts/ are skipped on --requeue.
# Submit from clone root after Tier 1a certifies work/s5_scale/pool_vit-patch32-cls.npz:
#   sbatch --exclude="$(cat work/qrp_candidates/exclude_nodes.txt)" results/2026-11_scale_disjoint_pool/scale_dp_array_vit.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
cd "$CLONE" || exit 2
echo "array_task=${SLURM_ARRAY_TASK_ID:-none} job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_scale_disjoint_pool/scale_dp_run.py --task "$SLURM_ARRAY_TASK_ID" --workers "$SLURM_CPUS_PER_TASK"
RC=$?
echo "exit=$RC end=$(date)"
exit $RC
