#!/bin/bash
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=vqc_quick_test
#SBATCH --output=slurm/vqc-model/logs/quick-test/%j.out
#SBATCH --error=slurm/vqc-model/logs/quick-test/%j.err

cd /home/sebasmos/orcd/pool/code/QML-MedImage
module load miniforge/24.3.0-0
conda activate qml-medimage

mkdir -p slurm/vqc-model/logs/quick-test

python -u scripts/VQC_.py \
    --data_path /orcd/pool/006/lceli_shared/DATASET/qml-mimic-cxr-embeddings/vit-base-patch16-224-embeddings/data_type11_n2371_seed0_vit_base_patch16_224_cls_embedding.parquet \
    --output_dir results/vqc-quick-test \
    --pca_features 32 \
    --reps 4 \
    --maxiter 200 \
    --num_epochs 1 \
    --num_batch 1 \
    --ansatz RealAmplitudes \
    --entanglement circular \
    --seed 42 \
    --single_mode
