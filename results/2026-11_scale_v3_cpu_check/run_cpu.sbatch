#!/bin/bash
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --job-name=QSC3w_cpu
#SBATCH --output=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs/cpu_%A_%a.log
# CPU-type check of scale v3 (RUNBOOK.md): the STORED design (stored run.py, unchanged, stored grids) on all
# 20 seeds under one family of numerical code paths.  SIDE (required) is haswell, cooperlake or skylakex.
# 132 units; unit u: cell index u % 66 of the stored map, seed chunks 0-4 and 5-9 for u < 66, 10-14 and 15-19
# for u >= 66, side by side with 8 workers each.  Array task i runs the units 3 i, 3 i + 1 and 3 i + 2 one
# after the other (the per-user limit on submitted jobs is shared with other work).  Resumable.
# From the clone root, with D the absolute path of the folder of this file:
#   haswell (any node; the transductive arm, units 33-65 and 99-131; the primary arm comes from the wide-grid run):
#     sbatch --export=ALL,SIDE=haswell --array=11-21,33-43 --exclude=$D/exclude_always.txt $D/run_cpu.sbatch
#   cooperlake (AVX-512 nodes with BF16 as they run; exit 99 on any other node):
#     sbatch --export=ALL,SIDE=cooperlake --array=0-43 --exclude=$D/exclude_for_cooperlake.txt $D/run_cpu.sbatch
#   skylakex (OPENBLAS_CORETYPE=SkylakeX on an AVX-512 node; exit 99 on a node without AVX-512):
#     sbatch --export=ALL,SIDE=skylakex --array=0-43 --exclude=$D/exclude_for_avx512.txt $D/run_cpu.sbatch
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
BASE=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid
LOGS=$BASE/logs
I=$SLURM_ARRAY_TASK_ID
G=${QSC3W_GROUP:-3}
cd "$CLONE" || exit 1
MD5=$(md5sum results/2026-11_scale_v3/run.py | cut -d" " -f1)
[ "$MD5" = "2986e039f0241e8fbe15fba9587767ee" ] || { echo "run.py md5 $MD5 differs from the stored one, stop"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
kern() { "$PY" -c "import numpy, scipy.linalg, sklearn.svm, threadpoolctl; d = {x.get('filepath', '').split('/')[-1].split('-')[0]: x.get('architecture') for x in threadpoolctl.threadpool_info() if x.get('internal_api') == 'openblas'}; print(d.get('libscipy_openblas64_'), d.get('libscipy_openblas'), sep='|')"; }
case "$SIDE" in
  haswell)    AVX=$("$PY" -c "from numpy._core._multiarray_umath import __cpu_features__ as f; print(' '.join(k for k, v in f.items() if k.startswith('AVX512') and v))")
              export OPENBLAS_CORETYPE=Haswell
              [ -n "$AVX" ] && export NPY_DISABLE_CPU_FEATURES="$AVX"
              WANT="Haswell|Haswell" ;;
  cooperlake) grep -q avx512_bf16 /proc/cpuinfo || { echo "task=$I host=$(hostname): no AVX-512 with BF16 on this node, exit 99"; exit 99; }
              WANT="SkylakeX|Cooperlake SkylakeX|SapphireRapids" ;;
  skylakex)   grep -q avx512f /proc/cpuinfo || { echo "task=$I host=$(hostname): no AVX-512 on this node, exit 99"; exit 99; }
              export OPENBLAS_CORETYPE=SkylakeX
              WANT="SkylakeX|SkylakeX" ;;
  *) echo "SIDE must be haswell, cooperlake or skylakex"; exit 1 ;;
esac
KERN=$(kern)
case " $WANT " in *" $KERN "*) ;; *) echo "task=$I host=$(hostname): kernels $KERN, wanted $WANT, exit 99"; exit 99 ;; esac
OUT=${QSC3W_OUT:-$BASE/cpu/$SIDE/parts}
echo "task=$I units=$((I * G))-$((I * G + G - 1)) side=$SIDE host=$(hostname) start=$(date) out=$OUT commit=$(git rev-parse --short HEAD)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//'); avx512f: $(grep -m1 -c avx512f /proc/cpuinfo); OPENBLAS_CORETYPE=${OPENBLAS_CORETYPE:-(not set)}; numpy AVX-512 paths: $([ -n "$NPY_DISABLE_CPU_FEATURES" ] && echo off || echo as on the node)"
echo "openblas kernels (numpy|scipy): $KERN"
RCALL=0
for U in $(seq $((I * G)) $((I * G + G - 1))); do
  [ "$U" -lt 132 ] || continue
  IDX=$((U % 66))
  if [ $((U / 66)) -eq 0 ]; then S1=0-4; S2=5-9; else S1=10-14; S2=15-19; fi
  "$PY" -u results/2026-11_scale_v3/run.py --index "$IDX" --seeds "$S1" --workers 8 --out "$OUT" >> "$LOGS/cpu_${SIDE}_task_${IDX}_s${S1}.log" 2>&1 &
  P1=$!
  "$PY" -u results/2026-11_scale_v3/run.py --index "$IDX" --seeds "$S2" --workers 8 --out "$OUT" >> "$LOGS/cpu_${SIDE}_task_${IDX}_s${S2}.log" 2>&1 &
  P2=$!
  wait $P1; RC1=$?
  wait $P2; RC2=$?
  echo "unit=$U index=$IDX seeds=$S1,$S2 exit=$RC1,$RC2 $(date)"
  RCALL=$((RCALL + RC1 + RC2))
done
echo "exit=$RCALL end=$(date)"
[ $RCALL -eq 0 ]
