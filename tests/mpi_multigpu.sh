#!/bin/bash
# mpi_multigpu.sh — Issue #15
#
# MPI multi-GPU wall-time comparison for Pure QSVM trace q8 DT9.
#
# Submits two jobs using medsiglip-448 embeddings:
#   1-GPU job  → tests/mpi_multigpu/medsiglip-448/1gpu/  (4h, 100G)
#   4-GPU job  → tests/mpi_multigpu/medsiglip-448/4gpu/  (2h, 400G)
#
# Both jobs run the identical Python command. The only difference is that the
# 4-GPU worker sets --ntasks=4 and --gres=gpu:h100:4, causing srun to spawn
# 4 MPI ranks. qsvm_cuda_embeddings_insurance.py distributes kernel matrix
# rows across ranks automatically (via comm_mpi / rank / size parameters),
# so no code changes are needed. Expected wall-time speedup: ~4×.
#
# Config: medsiglip-448, Pure QSVM trace q8, data_type9, seed_0,
#         C grid: 0.01,0.1,1,10,100
#
# Usage:
#   cd /orcd/pool/005/sebasmos/code/QML-MedImage
#   bash tests/mpi_multigpu.sh [--dry-run]
#
# Results: tests/mpi_multigpu/medsiglip-448/{1gpu,4gpu}/seed_0/metrics_summary.csv
# Logs:    tests/mpi_multigpu/medsiglip-448/{1gpu,4gpu}/logs/

set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

WORKER_1GPU="tests/mpi_multigpu_1gpu_worker.sh"
WORKER_4GPU="tests/mpi_multigpu_4gpu_worker.sh"
RESULT_1GPU="tests/mpi_multigpu/medsiglip-448/1gpu/seed_0/metrics_summary.csv"
RESULT_4GPU="tests/mpi_multigpu/medsiglip-448/4gpu/seed_0/metrics_summary.csv"

echo "=== MPI multi-GPU wall-time comparison (Issue #15) ==="
echo ""
echo "  Model:     medsiglip-448"
echo "  Script:    scripts/qsvm_cuda_embeddings_insurance.py"
echo "  Config:    Pure QSVM, trace normalization, q=8, DT9, seed_0"
echo "  C grid:    0.01, 0.1, 1, 10, 100"
echo ""
echo "  Test:      kernel matrix computation distributed across MPI ranks"
echo "             via srun --ntasks=N (each rank gets 1 H100 GPU)"
echo "  Expected:  ~4× wall-time speedup with 4 GPUs vs 1 GPU"
echo ""

TOTAL=0

# --- 1-GPU job ---
if [[ -f "$RESULT_1GPU" ]]; then
    echo "[SKIP] 1-GPU — results already exist at $RESULT_1GPU"
else
    if $DRY_RUN; then
        echo "[DRY-RUN] sbatch $WORKER_1GPU"
        echo "          partition=mit_preemptable, ntasks=1, gres=gpu:h100:1, mem=100G, time=4h"
    else
        JID=$(sbatch --parsable "$WORKER_1GPU")
        echo "[SUBMITTED] 1-GPU job → job $JID"
        echo "            Log: tests/mpi_multigpu/medsiglip-448/1gpu/logs/mpi_1gpu_${JID}.log"
        echo "            Monitor: squeue -j $JID"
    fi
    ((TOTAL++)) || true
fi

# --- 4-GPU job ---
if [[ -f "$RESULT_4GPU" ]]; then
    echo "[SKIP] 4-GPU — results already exist at $RESULT_4GPU"
else
    if $DRY_RUN; then
        echo "[DRY-RUN] sbatch $WORKER_4GPU"
        echo "          partition=mit_preemptable, ntasks=4, gres=gpu:h100:4, mem=400G, time=2h"
    else
        JID=$(sbatch --parsable "$WORKER_4GPU")
        echo "[SUBMITTED] 4-GPU job → job $JID"
        echo "            Log: tests/mpi_multigpu/medsiglip-448/4gpu/logs/mpi_4gpu_${JID}.log"
        echo "            Monitor: squeue -j $JID"
    fi
    ((TOTAL++)) || true
fi

echo ""
echo "Total jobs submitted: $TOTAL"
echo ""
echo "Results:"
echo "  1-GPU: $RESULT_1GPU"
echo "  4-GPU: $RESULT_4GPU"
echo ""
echo "After both jobs complete, compare wall-time via job accounting:"
echo "  sacct -j <JOB_ID> --format=JobID,Elapsed,MaxRSS"
