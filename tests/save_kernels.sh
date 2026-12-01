#!/bin/bash
# Submit --save_kernels QSVM jobs to capture quantum kernel matrices.
# Purpose: Eigenvalue spectra for paper — explains WHY QSVM works where classical collapses.
# Jobs: medsiglip-448 at q4 and q6, C=1, seed_0, data_type9.

set -euo pipefail

WORKER="tests/save_kernels_worker.sh"
MEDSIG_DATA="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/medsiglip-448-embeddings/20-seeds/seed_0/data_type9_n2371.parquet"

echo "=== Submitting save_kernels jobs ==="

# medsiglip-448 q4
JOB1=$(QUBITS=4 MODEL_LABEL=medsiglip-448 DATA_DIR="$MEDSIG_DATA" \
    sbatch --parsable "$WORKER")
echo "  medsiglip-448 q4 -> job $JOB1"

# medsiglip-448 q6
JOB2=$(QUBITS=6 MODEL_LABEL=medsiglip-448 DATA_DIR="$MEDSIG_DATA" \
    sbatch --parsable "$WORKER")
echo "  medsiglip-448 q6 -> job $JOB2"

echo ""
echo "Submitted jobs: $JOB1 $JOB2"
echo "Monitor with: squeue -u sebasmos"
echo "Kernels will be saved to: tests/save_kernels/medsiglip-448/data_type9/q{4,6}/"
