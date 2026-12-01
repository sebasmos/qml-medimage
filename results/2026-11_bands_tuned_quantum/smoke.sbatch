#!/bin/bash
# Smoke test: one small cell and the largest q, two seeds of each arm, both preprocessing arms, and the full-embedding
# candidates for two seeds; output outside the production folders.
#SBATCH --job-name=QTQ_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output=/orcd/pool/005/sebasmos/qtq_bands_tuned/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export QTQ_WORK=/orcd/pool/005/sebasmos/qtq_bands_tuned/smoke QTQ_STORE=/orcd/pool/005/sebasmos/data_private/bands_tunedq_smoke
echo "host=$(hostname) start=$(date)"
RC=0
$PY -u results/2026-11_bands_tuned_quantum/run.py cell --model rad-dino --q 4 --seeds 0,1,10,11 --n_jobs 8 || RC=1
$PY -u results/2026-11_bands_tuned_quantum/run.py cell --model medsiglip-v2 --q 16 --seeds 0 --n_jobs 8 || RC=1
$PY -u results/2026-11_bands_tuned_quantum/run.py full --model rad-dino --seeds 0,1,10,11 --n_jobs 8 || RC=1
$PY -u results/2026-11_bands_tuned_quantum/run.py cell --model rad-dino --q 4 --seeds 0,1,10,11 --n_jobs 8 || RC=1
echo "exit=$RC end=$(date)"
exit $RC
