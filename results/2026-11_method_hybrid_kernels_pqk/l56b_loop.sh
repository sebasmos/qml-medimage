#!/bin/bash
# Task loop of row L56b (RUNBOOK.md). Copy of r4_loop.sh with new file names: lock directories, done markers, deadline, stop after repeated failures.
# Usage: bash -l l56b_loop.sh LABEL DEADLINE_EPOCH ; tasks in tasks_l56b.tsv: arm model q seeds ; output parts_l56b_<arm> (resumable per seed inside run_l56b.py)
LABEL=${1:-L}; DEADLINE=${2:-0}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk || exit 2
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=${B_THREADS:-4} OPENBLAS_NUM_THREADS=${B_THREADS:-4} MKL_NUM_THREADS=${B_THREADS:-4}
TF=tasks_l56b.tsv; N=$(wc -l < $TF)
mkdir -p locks_l56b logs
DONE=0; FAILS=0
echo "[$LABEL] start $(date) host=$(hostname) tasks=$N deadline=$DEADLINE"
for PASS in 1 2; do
  for T in $(seq 1 $N); do
    if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[$LABEL] deadline reached"; break 2; fi
    [ -f locks_l56b/t${T}.done ] && continue
    L=locks_l56b/t${T}.lock
    if [ -d "$L" ] && [ -n "$(find "$L" -maxdepth 0 -mmin +${L56B_STALE:-100})" ]; then rmdir "$L" 2>/dev/null; fi
    mkdir "$L" 2>/dev/null || continue
    read ARM MODEL Q SEEDS < <(sed -n "${T}p" $TF)
    echo "[$LABEL] task=$T $ARM $MODEL q=$Q seeds=$SEEDS start=$(date +%T)"
    T0=$(date +%s)
    python -u run_l56b.py compute --arm $ARM --model $MODEL --q $Q --seeds $SEEDS
    RC=$?; EL=$(( $(date +%s) - T0 ))
    if [ $RC -eq 0 ]; then touch locks_l56b/t${T}.done; DONE=$((DONE + 1)); FAILS=0; echo "[$LABEL] task=$T done in ${EL}s"; else
      echo "[$LABEL] task=$T FAILED rc=$RC after ${EL}s" ; touch locks_l56b/t${T}.failed; rmdir "$L" 2>/dev/null
      FAILS=$((FAILS + 1))
      if [ "$EL" -lt 20 ] || [ "$FAILS" -ge 3 ]; then echo "[$LABEL] loop stops: failed at once (environment) or three times in a row"; exit 3; fi
    fi
  done
done
echo "[$LABEL] loop finished: $DONE tasks, $(date)"
