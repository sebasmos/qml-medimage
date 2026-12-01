#!/bin/bash
#SBATCH --job-name=QN3_ce
#SBATCH --partition=mit_quicktest,mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --array=0-8
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_comorbidity_labels_train_only/logs/%x_%A_%a.out
set -e
if [ -z "$CLEAN_EXPORT_ROOT" ] || [ -z "$CLEAN_OUT_CORE" ] || [ -z "$CLEAN_OUT_NULL" ]; then
  echo "ERROR: CLEAN_EXPORT_ROOT, CLEAN_OUT_CORE, CLEAN_OUT_NULL must be set" >&2
  exit 2
fi
cd "$CLEAN_EXPORT_ROOT/results/2026-11_method_comorbidity_labels_train_only" || exit 1
export PYTHONPATH="$CLEAN_EXPORT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
MODELS=(medsiglip-448-v2 rad-dino xraysiglip)
QS=(4 8 16)
T=$SLURM_ARRAY_TASK_ID
MODEL=${MODELS[$((T / 3))]}
Q=${QS[$((T % 3))]}
echo "task=$T model=$MODEL q=$Q job=$SLURM_JOB_ID host=$(hostname) export=$CLEAN_EXPORT_ROOT start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$PY" -u n3to_run.py compute --model "$MODEL" --q "$Q" --seeds 0 --out "$CLEAN_OUT_CORE" --n_jobs "$SLURM_CPUS_PER_TASK" --assert-export-root "$CLEAN_EXPORT_ROOT"
"$PY" -u n3to_run.py compute --null --model "$MODEL" --q "$Q" --seeds 0 --out "$CLEAN_OUT_NULL" --n_jobs "$SLURM_CPUS_PER_TASK" --assert-export-root "$CLEAN_EXPORT_ROOT"
RC=$?
echo "exit=$RC end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
exit $RC
