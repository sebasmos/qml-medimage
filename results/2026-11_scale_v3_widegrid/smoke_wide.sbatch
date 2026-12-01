#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node1632,node2610,node2635,node2805,node3006,node3207,node1702
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --job-name=QSC3w_smoke
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs/smoke_%j.log
# Smoke of the wide-grid run before production (RUNBOOK.md, checks before production): run_wide.py on stored
# task 14 (train_only RAD-DINO q = 32), seeds 0 to 4, and on seed 0 of train_only MedSigLIP full, into a
# separate folder; then the gate: the stored-design rows of task 14 against the stored part file, and the
# controls of aggregate_wide.py on the smoke output (stage 0 picks against the picks of the stored code).
# Submit from the clone root: sbatch results/2026-11_scale_v3_widegrid/smoke_wide.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid
OUT=$BASE/smoke
LOGS=$BASE/logs
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
# AVX2 code paths on every node (RUNBOOK.md): OpenBLAS Haswell kernels, numpy without its AVX-512 paths
AVX=$("$PY" -c "from numpy._core._multiarray_umath import __cpu_features__ as f; print(' '.join(k for k, v in f.items() if k.startswith('AVX512') and v))")
export OPENBLAS_CORETYPE=Haswell
[ -n "$AVX" ] && export NPY_DISABLE_CPU_FEATURES="$AVX"
echo "host=$(hostname) start=$(date) out=$OUT commit=$(git rev-parse --short HEAD)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//'); avx512f: $(grep -m1 -c avx512f /proc/cpuinfo); OPENBLAS_CORETYPE=$OPENBLAS_CORETYPE; NPY_DISABLE_CPU_FEATURES=${NPY_DISABLE_CPU_FEATURES:-(not set, no AVX-512 on this node)}"
"$PY" -c "import numpy, scipy.linalg, sklearn.svm, threadpoolctl; print('openblas kernel:', sorted({str(d.get('architecture')) for d in threadpoolctl.threadpool_info() if d.get('internal_api') == 'openblas'}))"
"$PY" -u results/2026-11_scale_v3_widegrid/run_wide.py --index 14 --seeds 0-4 --workers 8 --out "$OUT" > "$LOGS/smoke_wide_task14.log" 2>&1 &
P1=$!
"$PY" -u results/2026-11_scale_v3_widegrid/run_wide.py --index 10 --seeds 0-0 --workers 8 --out "$OUT" > "$LOGS/smoke_wide_task10.log" 2>&1 &
P2=$!
wait $P1; RC1=$?
wait $P2; RC2=$?
echo "exit=$RC1,$RC2 $(date)"
grep -h "  wide " "$LOGS/smoke_wide_task14.log" "$LOGS/smoke_wide_task10.log"
echo "=== gate 1: stored-design rows of task 14 against the stored part"
mkdir -p "$OUT/gate14" && cp "$OUT/stored_format/train_only__rad-dino_q32__s0-4.csv" "$OUT/gate14/"
"$PY" -u results/2026-11_scale_v3_seeds10to19/check_repro.py --stored /orcd/pool/005/sebasmos/qsc3_scale_v3/parts --rerun "$OUT/gate14" --out "$OUT/gate14_check.csv" | grep -v "outside the gate:"
echo "=== gate 2: controls of aggregate_wide.py on the smoke output"
"$PY" -u results/2026-11_scale_v3_widegrid/aggregate_wide.py --parts "$OUT" --out "$OUT/agg" --allow-incomplete
echo "end=$(date)"
