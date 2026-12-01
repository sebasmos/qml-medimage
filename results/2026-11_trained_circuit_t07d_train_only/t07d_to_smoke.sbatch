#!/bin/bash
#SBATCH --job-name=QTD_smoke
#SBATCH --partition=mit_quicktest,mit_preemptable,mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07d_to_private/logs/%x_%j.log
set -euo pipefail
REPO=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
D=$REPO/results/2026-11_trained_circuit_t07d_train_only
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export T07D_SMOKE=1
export T07D_SRC=$REPO/work/t07c_to_private/smoke/priv
export T07D_SEL=$REPO/work/t07c_to_private/smoke/root/selection.json
cd "$D"
echo "smoke job=$SLURM_JOB_ID host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
$PY -u t07d_to_run.py selftest
# Compare par=0 vs par=3 byte-identity on seed 17 q=4
for PAR in 0 3; do
  export T07D_ROOT=$REPO/work/t07d_to_private/smoke/p${PAR}/root
  export T07D_PRIV=$REPO/work/t07d_to_private/smoke/p${PAR}/priv
  rm -rf "$T07D_ROOT" "$T07D_PRIV"
  mkdir -p "$T07D_ROOT" "$T07D_PRIV"
  $PY -u t07d_to_run.py stageA --model rad-dino --q 4 --seed 17 --par "$PAR"
  $PY -u t07d_to_run.py stageB --model rad-dino --q 4 --seed 17 --kernel both --par "$PAR" --iters 260
done
$PY - <<'PY'
import glob, os, pandas as pd
base = "/orcd/pool/005/sebasmos/code/QML-MedImage-draft/work/t07d_to_private/smoke"
for sub in ("parts_stageA", "parts_stageB"):
    f0 = sorted(glob.glob(f"{base}/p0/root/{sub}/*.csv"))
    f3 = sorted(glob.glob(f"{base}/p3/root/{sub}/*.csv"))
    assert len(f0) == len(f3) and len(f0) > 0, (sub, len(f0), len(f3))
    for a, b in zip(f0, f3):
        da, db = pd.read_csv(a), pd.read_csv(b)
        assert da.equals(db), f"par=0 vs par=3 mismatch in {os.path.basename(a)}"
print("PAR0_VS_PAR3_IDENTICAL_OK")
PY
echo "smoke end=$(date)"
