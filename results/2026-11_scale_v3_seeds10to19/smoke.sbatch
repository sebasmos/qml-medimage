#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=QSC3x_smoke
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/logs/smoke_%j.log
# Smoke on seed 10 before production (RUNBOOK.md, checks before production, point 1): one seed of three
# tasks, written to a separate smoke folder.  Not used in any result.
# Submit from the clone root: sbatch results/2026-11_scale_v3_seeds10to19/smoke.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19
OUT=$BASE/smoke
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) start=$(date) out=$OUT commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_scale_v3/run.py --prep train_only --model rad-dino --q 32 --seeds 10 --workers 8 --out "$OUT" &
P1=$!
"$PY" -u results/2026-11_scale_v3/run.py --prep transductive --model medsiglip-448 --q full --seeds 10 --workers 8 --out "$OUT" &
P2=$!
wait $P1; RC1=$?
"$PY" -u results/2026-11_scale_v3/run.py --prep train_only --model vit-patch32-cls --q 20 --seeds 10 --workers 8 --out "$OUT"; RC3=$?
wait $P2; RC2=$?
echo "exit=$RC1,$RC2,$RC3 end=$(date)"
ls -l "$OUT"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ] && [ $RC3 -eq 0 ]
