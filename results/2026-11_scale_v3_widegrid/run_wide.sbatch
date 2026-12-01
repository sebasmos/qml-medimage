#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --exclude=node1700,node1801,node1632,node2610,node2635,node2805,node3006,node3207,node1702,node2303,node2009
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --job-name=QSC3w_wide
#SBATCH --array=0-21
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs/wide_%A_%a.log
# scale v3 with wider grids (primary arm, 33 cells, 20 seeds).  66 units; unit u: cell index u % 33 of the
# stored map (train_only arm), seed chunks 0-4 and 5-9 for u < 33, 10-14 and 15-19 for u >= 33, side by
# side with 8 workers each.  Array task i runs the units 3 i, 3 i + 1 and 3 i + 2 one after the other (the
# per-user limit on submitted jobs is shared with other work).  run_wide.py calls the stored run.py for
# the stored design and adds the ladder.
# Every task runs on the AVX2 code paths (OPENBLAS_CORETYPE=Haswell, numpy AVX-512 paths off; RUNBOOK.md).
# Resumable.  Submit from the clone root: sbatch results/2026-11_scale_v3_widegrid/run_wide.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid
OUT=${QSC3W_OUT:-$BASE/parts}
LOGS=$BASE/logs
I=$SLURM_ARRAY_TASK_ID
G=${QSC3W_GROUP:-3}
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
# AVX2 code paths on every node (RUNBOOK.md): OpenBLAS Haswell kernels, numpy without its AVX-512 paths
AVX=$("$PY" -c "from numpy._core._multiarray_umath import __cpu_features__ as f; print(' '.join(k for k, v in f.items() if k.startswith('AVX512') and v))")
export OPENBLAS_CORETYPE=Haswell
[ -n "$AVX" ] && export NPY_DISABLE_CPU_FEATURES="$AVX"
echo "task=$I units=$((I * G))-$((I * G + G - 1)) host=$(hostname) start=$(date) out=$OUT commit=$(git rev-parse --short HEAD)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//'); avx512f: $(grep -m1 -c avx512f /proc/cpuinfo); OPENBLAS_CORETYPE=$OPENBLAS_CORETYPE; NPY_DISABLE_CPU_FEATURES=${NPY_DISABLE_CPU_FEATURES:-(not set, no AVX-512 on this node)}"
"$PY" -c "import numpy, scipy.linalg, sklearn.svm, threadpoolctl; print('openblas kernel:', sorted({str(d.get('architecture')) for d in threadpoolctl.threadpool_info() if d.get('internal_api') == 'openblas'}))"
RCALL=0
for U in $(seq $((I * G)) $((I * G + G - 1))); do
  [ "$U" -lt 66 ] || continue
  IDX=$((U % 33))
  if [ $((U / 33)) -eq 0 ]; then S1=0-4; S2=5-9; else S1=10-14; S2=15-19; fi
  "$PY" -u results/2026-11_scale_v3_widegrid/run_wide.py --index "$IDX" --seeds "$S1" --workers 8 --out "$OUT" >> "$LOGS/wide_task_${IDX}_s${S1}.log" 2>&1 &
  P1=$!
  "$PY" -u results/2026-11_scale_v3_widegrid/run_wide.py --index "$IDX" --seeds "$S2" --workers 8 --out "$OUT" >> "$LOGS/wide_task_${IDX}_s${S2}.log" 2>&1 &
  P2=$!
  wait $P1; RC1=$?
  wait $P2; RC2=$?
  echo "unit=$U index=$IDX seeds=$S1,$S2 exit=$RC1,$RC2 $(date)"
  RCALL=$((RCALL + RC1 + RC2))
done
echo "exit=$RCALL end=$(date)"
[ $RCALL -eq 0 ]
