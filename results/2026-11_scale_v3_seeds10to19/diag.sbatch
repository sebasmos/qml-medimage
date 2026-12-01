#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --job-name=QSC3x_diag
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/logs/diag_%j.log
# Diagnosis of the reproduction gate that failed on 20 Nov 2026 (RUNBOOK.md, amendment 1): one stored task
# (IDX, seeds 0 to 4) is run again on a named node into its own scratch folder and compared with a
# reference folder (REF; default: the stored parts) by check_repro.py.  No seed of 10 to 19 is computed.
# sbatch --nodelist=<node> --export=ALL,IDX=14,TAG=<tag>[,REF=<dir>] results/2026-11_scale_v3_seeds10to19/diag.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19
HEREDIR=results/2026-11_scale_v3_seeds10to19
STORED=/orcd/pool/005/sebasmos/qsc3_scale_v3/parts
REF=${REF:-$STORED}
OUT=$BASE/diag_$TAG
[ -n "$IDX" ] && [ -n "$TAG" ] || { echo "IDX and TAG are needed"; exit 1; }
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
[ "$OUT" != "$STORED" ] || exit 1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
echo "task=$IDX tag=$TAG host=$(hostname) start=$(date) ref=$REF commit=$(git rev-parse --short HEAD)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//'); avx512f: $(grep -m1 -c avx512f /proc/cpuinfo); avx2: $(grep -m1 -c avx2 /proc/cpuinfo)"
"$PY" -c "import numpy, scipy, sklearn, pandas, joblib; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__, 'pandas', pandas.__version__, 'joblib', joblib.__version__)"
"$PY" -c "import threadpoolctl, json; import numpy; print(json.dumps([{k: d.get(k) for k in ('internal_api', 'version', 'architecture', 'num_threads', 'threading_layer')} for d in threadpoolctl.threadpool_info()]))"
"$PY" -u results/2026-11_scale_v3/run.py --index "$IDX" --workers 8 --out "$OUT" > "$BASE/logs/diag_${TAG}_task${IDX}.log" 2>&1; RC1=$?
echo "rerun exit=$RC1 $(date)"
"$PY" -u $HEREDIR/check_repro.py --stored "$REF" --rerun "$OUT" --out "$BASE/diag_check_${TAG}.csv" | grep -v "outside the gate:"
echo "end=$(date)"
