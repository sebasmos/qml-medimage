#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=QSC3x_agg
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/logs/agg_%j.log
# Aggregation and independent recount (no git).  Arguments after the file name go to aggregate_ext.py
# (for a test: --new-parts DIR --work DIR --out DIR); the recount then reads the same folders.
# Submit from the clone root: sbatch results/2026-11_scale_v3_seeds10to19/agg_ext.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
HEREDIR=results/2026-11_scale_v3_seeds10to19
NEW=${QSC3X_NEW:-/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/parts}
WORK=${QSC3X_WORK:-/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/agg}
OUT=${QSC3X_AGGOUT:-$CLONE/$HEREDIR}
cd "$CLONE" || exit 1
echo "host=$(hostname) start=$(date) new=$NEW work=$WORK out=$OUT commit=$(git rev-parse --short HEAD)"
"$PY" -u $HEREDIR/aggregate_ext.py --new-parts "$NEW" --work "$WORK" --out "$OUT"; RC1=$?
echo "aggregate_ext exit=$RC1"
"$PY" -u $HEREDIR/recount.py --new-parts "$NEW" --tables "$OUT" --out "$OUT/recount.txt"; RC2=$?
echo "recount exit=$RC2 end=$(date)"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ]
