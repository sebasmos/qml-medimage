#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=QSC3w_survey
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs/survey_%j.log
# Before the runbook of results/2026-11_scale_v3_cpu_check: how many sets of values exist on this cluster?
# One job per hardware shape (CPU count and memory; SHAPE is passed with --export and the node is chosen
# with --constraint, every node carries its own name as a feature).  On the node, seed 0 of stored tasks 14
# and 55 (stored run.py, unchanged) is computed as the node does it (native), with OPENBLAS_CORETYPE=SkylakeX
# (AVX-512 nodes only) and on the AVX2 paths (OPENBLAS_CORETYPE=Haswell, numpy AVX-512 paths off).  For each,
# one line "SIG ..." is printed with a checksum of every column other than the two timing columns.
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid
OUT=$BASE/cpu/survey/$SLURM_JOB_ID
cd "$CLONE" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
CPUM=$(lscpu | grep 'Model name' | sed 's/.*: *//')
AVX=$("$PY" -c "from numpy._core._multiarray_umath import __cpu_features__ as f; print(' '.join(k for k, v in f.items() if k.startswith('AVX512') and v))")
echo "shape=$SHAPE host=$(hostname) start=$(date)"
echo "cpu: $CPUM | L2: $(lscpu | grep 'L2 cache' | sed 's/.*: *//') | L3: $(lscpu | grep 'L3 cache' | sed 's/.*: *//') | numpy AVX-512 features: ${AVX:-none}"
info() { "$PY" -c "import numpy, scipy.linalg, sklearn.svm, threadpoolctl; print('KERNELS $1', '|'.join(f\"{d.get('filepath', '').split('/')[-1].split('-')[0]}={d.get('architecture')}\" for d in threadpoolctl.threadpool_info() if d.get('internal_api') == 'openblas'))"; }
sig() { cols=$(head -1 "$1" | tr "," "\n" | grep -n -v "^t_kernel_s$\|^t_total_s$" | cut -d: -f1 | paste -sd,); cut -d, -f$cols "$1" | md5sum | cut -c1-10; }
one() {   # $1 = setting name; environment set by the caller
  info "$1"
  "$PY" -u results/2026-11_scale_v3/run.py --index 14 --seeds 0 --workers 8 --out "$OUT/$1" > "$OUT/$1.task14.log" 2>&1 &
  P1=$!
  "$PY" -u results/2026-11_scale_v3/run.py --index 55 --seeds 0 --workers 8 --out "$OUT/$1" > "$OUT/$1.task55.log" 2>&1 &
  P2=$!
  wait $P1; R1=$?; wait $P2; R2=$?
  for f in "$OUT/$1"/*.csv; do echo "SIG|$SHAPE|$(hostname)|$CPUM|$1|$(basename $f)|$(sig $f)|exit=$R1,$R2"; done
}
mkdir -p "$OUT"
( one native )
if grep -q avx512f /proc/cpuinfo; then ( export OPENBLAS_CORETYPE=SkylakeX; one skylakex ); fi
( export OPENBLAS_CORETYPE=Haswell; [ -n "$AVX" ] && export NPY_DISABLE_CPU_FEATURES="$AVX"; one avx2paths )
echo "end=$(date)"
