#!/bin/bash
# Task loop of the third-review checks B27, B29, B30, B33 (pattern of b02_loop.sh: lock directories, done markers, deadline, stop after two failures).
# Usage: bash -l review_loop.sh LABEL DEADLINE_EPOCH ; tasks in tasks_review.tsv: mode model q seeds ; output parts_<mode>
LABEL=${1:-L}; DEADLINE=${2:-0}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk || exit 2
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=${B_THREADS:-4} OPENBLAS_NUM_THREADS=${B_THREADS:-4} MKL_NUM_THREADS=${B_THREADS:-4}
TF=tasks_review.tsv; N=$(wc -l < $TF)
mkdir -p locks_review parts_b27 parts_b29 parts_b30 parts_b33
DONE=0; FAILS=0
echo "[$LABEL] start $(date) host=$(hostname) tasks=$N deadline=$DEADLINE"
for PASS in 1 2; do
  for T in $(seq 1 $N); do
    if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[$LABEL] deadline reached"; break 2; fi
    [ -f locks_review/t${T}.done ] && continue
    L=locks_review/t${T}.lock
    if [ -d "$L" ] && [ -n "$(find "$L" -maxdepth 0 -mmin +90)" ]; then rmdir "$L" 2>/dev/null; fi
    mkdir "$L" 2>/dev/null || continue
    read MODE MODEL Q SEEDS < <(sed -n "${T}p" $TF)
    echo "[$LABEL] task=$T $MODE $MODEL q=$Q seeds=$SEEDS start=$(date +%T)"
    T0=$(date +%s)
    python -u run_b_review.py compute --mode $MODE --model $MODEL --q $Q --seeds $SEEDS --out parts_$MODE
    RC=$?; EL=$(( $(date +%s) - T0 ))
    if [ $RC -eq 0 ]; then touch locks_review/t${T}.done; DONE=$((DONE + 1)); FAILS=0; echo "[$LABEL] task=$T done in ${EL}s"; else
      rmdir "$L" 2>/dev/null; echo "[$LABEL] task=$T FAILED rc=$RC after ${EL}s"
      FAILS=$((FAILS + 1))
      if [ "$EL" -lt 20 ] || [ "$FAILS" -ge 2 ]; then echo "[$LABEL] loop stops: failed at once (environment) or twice in a row (code fault)"; exit 3; fi
    fi
  done
done
echo "[$LABEL] loop finished: $DONE tasks, $(date)"
