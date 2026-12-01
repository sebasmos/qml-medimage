#!/bin/bash
# Smoke test: kernel identity checks, two small cells with four discovery seeds, the largest q with one discovery seed,
# a resume pass, and the analysis in all modes with seeds 0, 1 standing in for the discovery arm and seeds 2, 3 for the
# hold-out arm. No seed of 10 to 19 is fitted or read. Output outside the production folders.
#SBATCH --job-name=QR2_smoke
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node4200,node3802,node1411
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/005/sebasmos/qr2_bands/logs/%x_%j.log
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft || exit 1
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
export PYTHONDONTWRITEBYTECODE=1
export QR2_WORK=/orcd/pool/005/sebasmos/qr2_bands/smoke QR2_STORE=/orcd/pool/005/sebasmos/data_private/bands_r2_smoke
export QR2_OUT=/orcd/pool/005/sebasmos/qr2_bands/smoke/out QR2_PARTIAL="0,1;2,3"
D=results/2026-11_bands_two_repetition
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
RC=0
$PY -u $D/run.py check --model rad-dino --q 4 --seeds 0 || RC=1
$PY -u $D/run.py check --model medsiglip-v2 --q 11 --seeds 0 || RC=1
$PY -u $D/run.py cell --model rad-dino --q 4 --seeds 0-3 --n_jobs 8 || RC=1
$PY -u $D/run.py cell --model vit-b32-timm --q 6 --seeds 0-3 --n_jobs 8 || RC=1
$PY -u $D/run.py cell --model rad-dino --q 4 --seeds 0-3 --n_jobs 8 || RC=1
for MODE in disc freeze holdout pooled20 compare; do
  echo "== analyze $MODE start=$(date)"
  $PY -u $D/analyze.py "$MODE" || { echo "analyze $MODE FAILED"; RC=1; break; }
done
$PY -u $D/run.py cell --model medsiglip-v2 --q 16 --seeds 0 --n_jobs 8 || RC=1
$PY -u $D/run.py check --model medsiglip-v2 --q 16 --seeds 0 || RC=1
echo "exit=$RC end=$(date)"
exit $RC
