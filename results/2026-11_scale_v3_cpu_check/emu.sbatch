#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_scale_v3_cpu_check/exclude_for_skylakex.txt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=QSC3w_pre
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs/pre_%j.log
# Before the runbooks (results/2026-11_scale_v3_cpu_check and results/2026-11_scale_v3_widegrid), on one
# AVX-512 node:
#  1. does OPENBLAS_CORETYPE reproduce the difference between CPU types exactly?  Stored tasks 14 and 55
#     (seeds 0 to 4, stored run.py unchanged) under three settings, compared by check_repro.py with the
#     stored parts (written on Haswell-kernel nodes) and with the rerun of 20 Nov on node1703 (SkylakeX).
#  2. mech.py: float32 against float64 preprocessing under the two kernel families.
#  3. probe.py: seconds per SVM fit at C above the stored grid (no score computed).
# Submit from the clone root: sbatch results/2026-11_scale_v3_cpu_check/emu.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid
CPU=$BASE/cpu
HEREDIR=results/2026-11_scale_v3_cpu_check
STORED=/orcd/pool/005/sebasmos/qsc3_scale_v3/parts
RERUN1703=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/repro
CHECK=results/2026-11_scale_v3_seeds10to19/check_repro.py
cd "$CLONE" || exit 1
export PYTHONDONTWRITEBYTECODE=1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
echo "host=$(hostname) start=$(date) commit=$(git rev-parse --short HEAD)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//'); avx512f: $(grep -m1 -c avx512f /proc/cpuinfo)"
grep -q avx512f /proc/cpuinfo || { echo "this node has no AVX-512: exit 99, submit again with this node excluded"; exit 99; }
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
AVX=$("$PY" -c "from numpy._core._multiarray_umath import __cpu_features__ as f; print(' '.join(k for k, v in f.items() if k.startswith('AVX512') and v))")
echo "AVX-512 features numpy sees on this node: $AVX"
info() { "$PY" -c "import numpy, scipy.linalg, sklearn.svm, threadpoolctl; print('  blas:', [(d.get('internal_api'), d.get('version'), d.get('architecture'), d.get('filepath', '').split('/')[-1]) for d in threadpoolctl.threadpool_info()])"; }
run_pair() {   # $1 = tag; environment already set by the caller
  mkdir -p "$CPU/emu_$1"
  "$PY" -u results/2026-11_scale_v3/run.py --index 14 --workers 8 --out "$CPU/emu_$1" > "$BASE/logs/emu_$1_task14.log" 2>&1 &
  P1=$!
  "$PY" -u results/2026-11_scale_v3/run.py --index 55 --workers 8 --out "$CPU/emu_$1" > "$BASE/logs/emu_$1_task55.log" 2>&1 &
  P2=$!
  wait $P1; R1=$?; wait $P2; R2=$?
  echo "  setting $1: exit=$R1,$R2 $(date)"
}
echo "--- setting haswell: OPENBLAS_CORETYPE=Haswell"
( export OPENBLAS_CORETYPE=Haswell; info; run_pair haswell )
echo "--- setting haswell_npy: OPENBLAS_CORETYPE=Haswell and NPY_DISABLE_CPU_FEATURES=(the AVX-512 features above)"
( export OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="$AVX"; info; run_pair haswell_npy )
echo "--- setting skylakex: OPENBLAS_CORETYPE=SkylakeX"
( export OPENBLAS_CORETYPE=SkylakeX; info; run_pair skylakex )
echo "=== haswell against the stored parts"
"$PY" -u $CHECK --stored "$STORED" --rerun "$CPU/emu_haswell" --out "$CPU/emu_check_haswell.csv" | grep -v "outside the gate:"
echo "=== haswell_npy against the stored parts"
"$PY" -u $CHECK --stored "$STORED" --rerun "$CPU/emu_haswell_npy" --out "$CPU/emu_check_haswell_npy.csv" | grep -v "outside the gate:"
echo "=== skylakex against the rerun of 20 Nov on node1703"
"$PY" -u $CHECK --stored "$RERUN1703" --rerun "$CPU/emu_skylakex" --out "$CPU/emu_check_skylakex.csv" | grep -v "outside the gate:"
echo "=== skylakex against the stored parts (expected to differ)"
"$PY" -u $CHECK --stored "$STORED" --rerun "$CPU/emu_skylakex" --out "$CPU/emu_check_skylakex_vs_stored.csv" | grep -v "outside the gate:"
echo "=== mechanism"
OPENBLAS_CORETYPE=Haswell "$PY" -u $HEREDIR/mech.py --save "$CPU/mech_haswell.npz"
OPENBLAS_CORETYPE=SkylakeX "$PY" -u $HEREDIR/mech.py --save "$CPU/mech_skylakex.npz" > /dev/null
"$PY" -u $HEREDIR/mech.py --compare "$CPU/mech_haswell.npz" "$CPU/mech_skylakex.npz" --out $HEREDIR/mechanism.csv
rm -f "$CPU/mech_haswell.npz" "$CPU/mech_skylakex.npz"
echo "=== timing probe (no score computed)"
"$PY" -u results/2026-11_scale_v3_widegrid/probe.py --out results/2026-11_scale_v3_widegrid/probe_timing.csv --workers 16
echo "end=$(date)"
