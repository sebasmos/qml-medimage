#!/bin/bash
#SBATCH --job-name=QWGTO_smk
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid_train_only/logs/%x_%j.out
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_widegrid_train_only
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
echo "smoke job=$SLURM_JOB_ID host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
$PY -u wgto_run.py --variant zz_r2_b0.5 --model rad-dino --q 4 --seeds 0 --out smoke --part-name smoke_check.csv --n_jobs "$SLURM_CPUS_PER_TASK"
$PY -u wgto_run.py --variant zz_r2_b0.5 --model medsiglip-448 --q 16 --seeds 0 --out smoke --part-name smoke_check.csv --n_jobs "$SLURM_CPUS_PER_TASK"
$PY -u -c '
import pandas as pd
df = pd.read_csv("smoke/smoke_check.csv")
print("smoke rows:", len(df), "k_max:", df["k_max"].unique().tolist())
print("max_abs_test_angle:", df["max_abs_test_angle"].max(), "max_abs_train_angle:", df["max_abs_train_angle"].max())
assert len(df) == 2, f"Expected 2 rows, got {len(df)}"
assert df["max_abs_test_angle"].max() > 1.0, "FAIL: unclipped TO test angle did not exceed 1.0!"
assert (df["test_rows_outside_range"] > 0).any(), "FAIL: expected test rows outside [-1, 1]"
for k in range(5):
    for arm in ("q", "rbf", "lin", "pca_logreg", "full_rbf", "full_logreg"):
        assert f"k{k}_{arm}_acc" in df.columns and df[f"k{k}_{arm}_acc"].notna().all()
print("SMOKE_UNCLIPPED_TO_AUDIT=PASS")
'
echo "end=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
