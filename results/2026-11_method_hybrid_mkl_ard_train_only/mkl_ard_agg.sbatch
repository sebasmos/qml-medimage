#!/bin/bash
#SBATCH --job-name=QMKL_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_hybrid_mkl_ard_train_only/logs/%x_%j.out
export PYTHONDONTWRITEBYTECODE=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_method_hybrid_mkl_ard_train_only || exit 1
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -W error::SyntaxWarning -u mkl_ard_aggregate.py && \
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -W error::SyntaxWarning -u recompute_independent.py
