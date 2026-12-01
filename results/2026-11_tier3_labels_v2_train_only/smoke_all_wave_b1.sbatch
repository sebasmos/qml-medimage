#!/bin/bash
#SBATCH --job-name=QB1_smk
#SBATCH --partition=mit_quicktest,mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_tier3_labels_v2_train_only/logs/%x_%j.out
set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1

echo "=== COUNTS ==="
"$PY" -u results/2026-11_method_chexpert_labels_train_only/g2to_run.py counts --seeds 0-4
"$PY" -u results/2026-11_method_comorbidity_labels_train_only/n3to_run.py counts --seeds 0-9

diff -u results/2026-11_method_chexpert_labels/testable.json results/2026-11_method_chexpert_labels_train_only/testable.json
diff -u results/2026-11_method_comorbidity_labels/testable.json results/2026-11_method_comorbidity_labels_train_only/testable.json

echo "=== SMOKE GAP-2a ==="
"$PY" -u results/2026-11_tier3_labels_v2_train_only/lv2to_run.py --model rad-dino --q 4 --label sex_F --seeds 0 --out results/2026-11_tier3_labels_v2_train_only/smoke

echo "=== SMOKE GAP-3 ==="
"$PY" -u results/2026-11_method_chexpert_insurance_train_only/r4to_run.py --model medsiglip --q 4 --seeds 0 --out results/2026-11_method_chexpert_insurance_train_only/smoke --n_jobs 8

echo "=== SMOKE GAP-2b core + null + s1 ==="
"$PY" -u results/2026-11_method_chexpert_labels_train_only/g2to_run.py compute --model rad-dino --q 4 --label "No Finding" --seeds 0 --out results/2026-11_method_chexpert_labels_train_only/smoke --n_jobs 8
"$PY" -u results/2026-11_method_chexpert_labels_train_only/g2to_run.py compute --null --model rad-dino --q 4 --label "No Finding" --seeds 0 --out results/2026-11_method_chexpert_labels_train_only/smoke_null --n_jobs 8
"$PY" -u results/2026-11_method_chexpert_labels_train_only/g2to_run.py s1 --model rad-dino --q 8 --label "No Finding" --seeds 0 --out results/2026-11_method_chexpert_labels_train_only/smoke_s1 --n_jobs 8

echo "=== SMOKE GAP-2c core + null ==="
"$PY" -u results/2026-11_method_comorbidity_labels_train_only/n3to_run.py compute --model rad-dino --q 4 --label C2 --seeds 0 --out results/2026-11_method_comorbidity_labels_train_only/smoke --n_jobs 8
"$PY" -u results/2026-11_method_comorbidity_labels_train_only/n3to_run.py compute --null --model rad-dino --q 4 --label C2 --seeds 0 --out results/2026-11_method_comorbidity_labels_train_only/smoke_null --n_jobs 8

echo "SMOKE_ALL_PASS"
