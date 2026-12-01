#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=QSC3x_repro
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/logs/repro_%j.log
# Before production (RUNBOOK.md, checks before production, points 2 and 3): stored tasks 14 and 55
# (seeds 0 to 4) are run again with today's code and environment into a scratch folder and compared with
# the stored part files; the package list is frozen and compared; the overlap of seeds is counted.
# Submit from the clone root: sbatch results/2026-11_scale_v3_seeds10to19/repro.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19
HEREDIR=results/2026-11_scale_v3_seeds10to19
STORED=/orcd/pool/005/sebasmos/qsc3_scale_v3/parts
OUT=$BASE/repro
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
[ "$OUT" != "$STORED" ] || { echo "scratch folder equals the stored parts folder, stop"; exit 1; }
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "host=$(hostname) start=$(date) out=$OUT commit=$(git rev-parse --short HEAD)"
"$PY" -u results/2026-11_scale_v3/run.py --index 14 --workers 8 --out "$OUT" > "$BASE/logs/repro_task14.log" 2>&1 &
P1=$!
"$PY" -u results/2026-11_scale_v3/run.py --index 55 --workers 8 --out "$OUT" > "$BASE/logs/repro_task55.log" 2>&1 &
P2=$!
wait $P1; RC1=$?
wait $P2; RC2=$?
echo "rerun exit=$RC1,$RC2 $(date)"
"$PY" -u $HEREDIR/check_repro.py --stored "$STORED" --rerun "$OUT" --out $HEREDIR/repro_check.csv; RC3=$?
echo "check_repro exit=$RC3"
"$PY" -m pip freeze > $HEREDIR/environment-qml-medimage.txt 2> "$BASE/logs/pip_freeze.err"
echo "package list: $(wc -l < $HEREDIR/environment-qml-medimage.txt) lines; lines that differ from the stored list:"
diff <(sort results/2026-11_scale_v3/environment-qml-medimage.txt) <(sort $HEREDIR/environment-qml-medimage.txt) && echo "none (identical package list)"
"$PY" -u $HEREDIR/seed_overlap.py --out $HEREDIR/seed_overlap.csv; RC4=$?
echo "seed_overlap exit=$RC4 end=$(date)"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ] && [ $RC3 -eq 0 ]
