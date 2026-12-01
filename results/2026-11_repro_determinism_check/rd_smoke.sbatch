#!/bin/bash
#SBATCH --job-name=QRD_smoke
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_smoke_%j.log
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_repro_determinism_check/logs/QRD_smoke_%j.log
set -uo pipefail

REPO="/orcd/pool/005/sebasmos/code/QML-MedImage-draft"
DIR="$REPO/results/2026-11_repro_determinism_check"
WORK="${SLURM_TMPDIR:-/tmp}/rd_export_${SLURM_JOB_ID}"
PY="/home/sebasmos/.conda/envs/qml-medimage/bin/python"
mkdir -p "$DIR/logs" "$DIR/smoke" "$WORK"
trap 'rm -rf "$WORK"' EXIT

echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) work_tmp=$WORK commit=$(git -C "$REPO" rev-parse --short HEAD)"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. Export clean archives into node-local /tmp (zero pool inodes!)
"$PY" -B -u "$DIR/rd_select.py" --folders "2026-11_bands_disjoint_pool,2026-11_scale_disjoint_pool" --export-clean --work-base "$WORK" || exit 1

RC=0
# 2. Double-run smoke unit from 2026-11_bands_disjoint_pool (run_a + run_b in fresh subprocesses)
F1="2026-11_bands_disjoint_pool"
U1="cell_train_only_rad-dino_q4_k00"
EXP1="$WORK/$F1/export"
ORIG1=$("$PY" -B -c "import pandas as pd; print(pd.read_csv('$REPO/results/$F1/parts/$U1.csv', usecols=['host'])['host'].iloc[0])")
for RL in run_a run_b; do
  RD_EXPORT="$EXP1" PYTHONPATH="$DIR/pyhook:$EXP1" \
    "$PY" -B -u "$DIR/rd_run.py" \
      --folder "$F1" --unit-id "$U1" --run-label "$RL" \
      --export-root "$EXP1" --out-dir "$DIR/smoke/$F1/$RL" \
      --orig-node "$ORIG1" --n-jobs "$SLURM_CPUS_PER_TASK" --force || RC=1
done

# 3. Single-run smoke unit from 2026-11_scale_disjoint_pool
F2="2026-11_scale_disjoint_pool"
U2="unit_train_only__rad-dino__q20__k00"
EXP2="$WORK/$F2/export"
ORIG2=$("$PY" -B -c "import pandas as pd; print(pd.read_csv('$REPO/results/$F2/parts/$U2.csv', usecols=['host'])['host'].iloc[0])")
RD_EXPORT="$EXP2" PYTHONPATH="$DIR/pyhook:$EXP2" \
  "$PY" -B -u "$DIR/rd_run.py" \
    --folder "$F2" --unit-id "$U2" --run-label run_a \
    --export-root "$EXP2" --out-dir "$DIR/smoke/$F2/run_a" \
    --orig-node "$ORIG2" --n-jobs "$SLURM_CPUS_PER_TASK" --force || RC=1

# 4. Smoke diff verification (aggregates only; never touches parts/)
"$PY" -B -u - <<EOF || RC=1
import json, os, sys
sys.path.insert(0, "$DIR")
import rd_aggregate as agg
r_ab = agg.compare_unit_files("$DIR/smoke/$F1/run_a", "$DIR/smoke/$F1/run_b", ["$U1.csv"])
r_ao = agg.compare_unit_files("$DIR/smoke/$F1/run_a", "$REPO/results/$F1/parts", ["$U1.csv"])
r_s2 = agg.compare_unit_files("$DIR/smoke/$F2/run_a", "$REPO/results/$F2/parts", ["$U2.csv"])
summary = {
    "status": "SMOKE_OK",
    "host": os.uname().nodename,
    "bands_same_node_ab": r_ab,
    "bands_cross_node_a_vs_orig": r_ao,
    "scale_cross_node_a_vs_orig": r_s2,
}
with open("$DIR/smoke/smoke_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("SMOKE_DIFF_SUMMARY:", json.dumps(summary), flush=True)
EOF

echo "exit=$RC end=$(date -Is)"
exit $RC
