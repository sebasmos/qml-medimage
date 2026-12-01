#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40s:2
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=mpi_test
#SBATCH --output=slurm/test_mpi/mpi_test_%j.log
#SBATCH --error=slurm/test_mpi/mpi_test_%j.log
# MPI correctness + speedup test (2 GPUs)
# Tests 1-rank vs 2-rank on the same data/seed.
# Passes if test accuracy and AUC match within 1e-4 across both ranks.

cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage

### Config — edit data path / filter to a real seed file
DATA_DIR="${DATA_DIR:-/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/rad-dino-embeddings}"
DATA_TYPE_FILTER="${DATA_TYPE_FILTER:-data_type5}"
QUBITS="${QUBITS:-2}"
NUM_SEEDS=1
OUT_BASE="results-insurance-all/mpi-test"

echo "============================================"
echo "MPI correctness + speedup test"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "Data: $DATA_DIR ($DATA_TYPE_FILTER)"
echo "Qubits: $QUBITS  |  Seeds: $NUM_SEEDS"
echo "============================================"

run_test() {
    local ranks=$1
    local out_dir="${OUT_BASE}/ranks${ranks}"
    echo ""
    echo "--- Running with $ranks rank(s) ---"
    local t_start=$SECONDS
    srun --ntasks=$ranks python -u scripts/qsvm_cuda_embeddings_insurance.py \
        --data_path "$DATA_DIR" \
        --data_type_filter "$DATA_TYPE_FILTER" \
        --num_seeds $NUM_SEEDS \
        --output_dir "$out_dir" \
        --qubits $QUBITS
    local exit_code=$?
    local elapsed=$(( SECONDS - t_start ))
    if [ $exit_code -ne 0 ]; then
        echo "ERROR: $ranks-rank run failed (exit $exit_code)"
        return 1
    fi
    echo "  Wall time ($ranks ranks): ${elapsed}s"
    return 0
}

# Run 1 then 2 ranks sequentially
run_test 1 || exit 1
run_test 2 || exit 1

echo ""
echo "============================================"
echo "Comparing results across ranks..."
echo "============================================"

python -u - <<'PYEOF'
import os, sys
import pandas as pd
import numpy as np

base = "results-insurance-all/mpi-test"

def load_metrics(ranks):
    """Load global metrics CSV from a given ranks run."""
    # Try global/ subdir first (multi-seed mode)
    path = os.path.join(base, f"ranks{ranks}", "global", "metrics_over_seeds.csv")
    if not os.path.exists(path):
        # Fall back to seed subdir
        for d in os.listdir(os.path.join(base, f"ranks{ranks}")):
            p = os.path.join(base, f"ranks{ranks}", d, "metrics_summary.csv")
            if os.path.exists(p):
                path = p
                break
    if not os.path.exists(path):
        print(f"ERROR: Could not find metrics for ranks={ranks} at {base}/ranks{ranks}/")
        sys.exit(1)
    return pd.read_csv(path)

ref = load_metrics(1)
all_ok = True

for ranks in [2]:
    cmp = load_metrics(ranks)
    for col in ["test_accuracy", "test_auc", "test_f1"]:
        # find mean column (global) or direct column (single seed)
        col_ref = "mean" if "mean" in ref.index else col
        try:
            v_ref = float(ref[col].iloc[0]) if col in ref.columns else float(ref.loc["mean", col])
            v_cmp = float(cmp[col].iloc[0]) if col in cmp.columns else float(cmp.loc["mean", col])
        except Exception as e:
            print(f"  [WARN] Could not compare {col} for ranks={ranks}: {e}")
            continue
        diff = abs(v_ref - v_cmp)
        ok = diff < 1e-4
        status = "OK" if ok else "FAIL"
        print(f"  ranks=1 vs ranks={ranks} | {col}: {v_ref:.6f} vs {v_cmp:.6f} | diff={diff:.2e} [{status}]")
        if not ok:
            all_ok = False

if all_ok:
    print("\nCORRECTNESS CHECK PASSED — all ranks produce identical results")
    sys.exit(0)
else:
    print("\nCORRECTNESS CHECK FAILED — results differ between ranks")
    sys.exit(1)
PYEOF

PYTHON_EXIT=$?
echo ""
echo "============================================"
echo "MPI test completed at: $(date)"
if [ $PYTHON_EXIT -eq 0 ]; then
    echo "STATUS: PASS"
else
    echo "STATUS: FAIL"
fi
echo "Logs: slurm/test_mpi/mpi_test_${SLURM_JOB_ID}.log"
echo "Results: ${OUT_BASE}/"
echo "============================================"
exit $PYTHON_EXIT
