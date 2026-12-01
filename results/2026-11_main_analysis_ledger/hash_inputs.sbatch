#!/bin/bash
#SBATCH --job-name=ledger_hash_inputs
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_main_analysis_ledger/logs/hash_inputs_%j.out
#SBATCH --error=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_main_analysis_ledger/logs/hash_inputs_%j.err

set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
mkdir -p results/2026-11_main_analysis_ledger/logs
echo "Host: $(hostname) Date: $(date -Is) Commit: $(git rev-parse HEAD)"
$HOME/.conda/envs/qml-medimage/bin/python -B results/2026-11_main_analysis_ledger/hash_inputs.py --workers 4 "$@"
