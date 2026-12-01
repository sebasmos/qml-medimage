#!/bin/bash
#SBATCH --partition=mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --job-name=sanity_qsvm
#SBATCH --output=results/2026-11_sanity/logs/sanity_%j.log
#SBATCH --error=results/2026-11_sanity/logs/sanity_%j.log
###############################################################################
# Sanity check after restoring the dataset: rerun one stored QSVM config with the
# exact command of slurm/multiseed_medsig_dt9.sh and compare to tests/multiseed_*.
#   QUBITS=4 SEED=0 sbatch slurm/sanity_qsvm_rerun.sh
###############################################################################
cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
module load cuda/12.4.0
conda activate qml-medimage
QUBITS="${QUBITS:-4}"; SEED="${SEED:-0}"; MODEL="${MODEL:-medsiglip-448}"
case "$MODEL" in
  medsiglip-448)   SUB=medsiglip-448-embeddings;        FILTER=data_type9 ;;
  rad-dino)        SUB=rad-dino-embeddings;             FILTER=data_type9 ;;
  vit-patch32-cls) SUB=vit-base-patch32-224-embeddings; FILTER="data_type9+cls_embedding" ;;
esac
DATA_DIR="/orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/${SUB}/20-seeds/seed_${SEED}"
OUTPUT_DIR="results/2026-11_sanity/${MODEL}_q${QUBITS}_seed${SEED}"
mkdir -p "$OUTPUT_DIR"
echo "=== sanity rerun ${MODEL} q${QUBITS} seed${SEED} job ${SLURM_JOB_ID} $(hostname) $(date) ==="
nvidia-smi --query-gpu=name --format=csv,noheader
# Nov 2026: --normalize_method none (was trace, which left K_test raw; results/2026-11_audit/)
python -u scripts/qsvm_cuda_embeddings_insurance.py \
    --data_path "$DATA_DIR" --data_type_filter "$FILTER" \
    --output_dir "$OUTPUT_DIR" --qubits "$QUBITS" \
    --normalize_method none --c_values "1.0" --num_seeds 1 --single_mode
echo "=== exit $? $(date) ==="
# keep file counts low: drop the pickled model/sample dumps, keep metrics + info
rm -f "$OUTPUT_DIR"/*.pkl "$OUTPUT_DIR"/*.png
