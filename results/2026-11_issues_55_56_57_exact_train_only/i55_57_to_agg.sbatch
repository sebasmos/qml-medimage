#!/bin/bash
#SBATCH --job-name=QI55_agg
#SBATCH --partition=mit_quicktest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_issues_55_56_57_exact_train_only/logs/%x_%j.out
export PYTHONDONTWRITEBYTECODE=1
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_issues_55_56_57_exact_train_only || exit 1
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -W error::SyntaxWarning -u i55_57_to_aggregate.py && \
/home/sebasmos/.conda/envs/qml-medimage/bin/python -B -W error::SyntaxWarning -u recompute_independent.py
