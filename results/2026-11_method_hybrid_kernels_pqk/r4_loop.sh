#!/bin/bash
# Task loop of the round-4 experiments (RUNBOOK.md, rows L55 to X03). Pattern of review_loop.sh: lock directories, done markers, deadline, stop after two failures.
# Usage: bash -l r4_loop.sh LABEL DEADLINE_EPOCH ; tasks in tasks_r4.tsv: mode model q seeds ; output parts_<mode> (resumable per seed inside run_r4.py)
LABEL=${1:-L}; DEADLINE=${2:-0}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk || exit 2
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=${B_THREADS:-4} OPENBLAS_NUM_THREADS=${B_THREADS:-4} MKL_NUM_THREADS=${B_THREADS:-4}
TF=tasks_r4.tsv; N=$(wc -l < $TF)
mkdir -p locks_r4 logs
DONE=0; FAILS=0
echo "[$LABEL] start $(date) host=$(hostname) tasks=$N deadline=$DEADLINE"
for PASS in 1 2; do
  for T in $(seq 1 $N); do
    if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[$LABEL] deadline reached"; break 2; fi
    [ -f locks_r4/t${T}.done ] && continue
    L=locks_r4/t${T}.lock
    if [ -d "$L" ] && [ -n "$(find "$L" -maxdepth 0 -mmin +${R4_STALE:-100})" ]; then rmdir "$L" 2>/dev/null; fi
    mkdir "$L" 2>/dev/null || continue
    read MODE MODEL Q SEEDS < <(sed -n "${T}p" $TF)
    echo "[$LABEL] task=$T $MODE $MODEL q=$Q seeds=$SEEDS start=$(date +%T)"
    T0=$(date +%s)
    python -u run_r4.py compute --mode $MODE --model $MODEL --q $Q --seeds $SEEDS
    RC=$?; EL=$(( $(date +%s) - T0 ))
    if [ $RC -eq 0 ]; then touch locks_r4/t${T}.done; DONE=$((DONE + 1)); FAILS=0; echo "[$LABEL] task=$T done in ${EL}s"; else
      echo "[$LABEL] task=$T FAILED rc=$RC after ${EL}s" ; touch locks_r4/t${T}.failed
      FAILS=$((FAILS + 1))
      if [ "$EL" -lt 20 ] || [ "$FAILS" -ge 3 ]; then echo "[$LABEL] loop stops: failed at once (environment) or three times in a row"; exit 3; fi
    fi
  done
done
echo "[$LABEL] loop finished: $DONE tasks, $(date)"
