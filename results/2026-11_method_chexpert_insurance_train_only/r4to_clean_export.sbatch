#!/bin/bash
#SBATCH --job-name=QR4_ce
#SBATCH --partition=mit_quicktest,mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --array=0-3
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_chexpert_insurance_train_only/logs/%x_%A_%a.out
set -e
if [ -z "$CLEAN_EXPORT_ROOT" ] || [ -z "$CLEAN_OUT_DIR" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT and CLEAN_OUT_DIR must be set" >&2
  exit 2
fi
cd "$CLEAN_EXPORT_ROOT/results/2026-11_method_chexpert_insurance_train_only" || exit 1
export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
MODELS=(medsiglip rad-dino xraysiglip vit-b32-timm)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
echo "task=$SLURM_ARRAY_TASK_ID model=$MODEL job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
/home/sebasmos/.conda/envs/qml-medimage/bin/python -u r4to_run.py \
  --model "$MODEL" --seeds 0 --n_jobs "$SLURM_CPUS_PER_TASK" \
  --out "$CLEAN_OUT_DIR" \
  --emb-dir "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/005/sebasmos/r4_chexpert/embeddings" \
  --assert-export-root "$CLEAN_EXPORT_ROOT"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
