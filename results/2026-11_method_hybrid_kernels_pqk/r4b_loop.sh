#!/bin/bash
# Task loop of round 4b (RUNBOOK rows L57b, T07b, O08b). Pattern of r4_loop.sh: lock directories, done markers, deadline, stop after repeated failures.
# Usage: bash -l r4b_loop.sh LABEL DEADLINE_EPOCH TASKFILE STALE_MINUTES ; tasks: mode model q seeds ; outputs parts_<mode> (resumable per seed inside run_r4b.py)
LABEL=${1:-L}; DEADLINE=${2:-0}; TF=${3:-tasks_r4b.tsv}; STALE=${4:-100}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk || exit 2
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=${B_THREADS:-4} OPENBLAS_NUM_THREADS=${B_THREADS:-4} MKL_NUM_THREADS=${B_THREADS:-4}
N=$(wc -l < $TF); LD=locks_$(basename $TF .tsv)
mkdir -p $LD logs
DONE=0; FAILS=0
echo "[$LABEL] start $(date) host=$(hostname) tasks=$N file=$TF deadline=$DEADLINE"
for PASS in 1 2; do
  for T in $(seq 1 $N); do
    if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[$LABEL] deadline reached"; break 2; fi
    [ -f $LD/t${T}.done ] && continue
    L=$LD/t${T}.lock
    if [ -d "$L" ] && [ -n "$(find "$L" -maxdepth 0 -mmin +$STALE)" ]; then rmdir "$L" 2>/dev/null; fi
    mkdir "$L" 2>/dev/null || continue
    read MODE MODEL Q SEEDS < <(sed -n "${T}p" $TF)
    echo "[$LABEL] task=$T $MODE $MODEL q=$Q seeds=$SEEDS start=$(date +%T)"
    T0=$(date +%s)
    python -u run_r4b.py compute --mode $MODE --model $MODEL --q $Q --seeds $SEEDS
    RC=$?; EL=$(( $(date +%s) - T0 ))
    if [ $RC -eq 0 ]; then touch $LD/t${T}.done; DONE=$((DONE + 1)); FAILS=0; echo "[$LABEL] task=$T done in ${EL}s"; else
      echo "[$LABEL] task=$T FAILED rc=$RC after ${EL}s"; touch $LD/t${T}.failed
      FAILS=$((FAILS + 1))
      if [ "$EL" -lt 20 ] || [ "$FAILS" -ge 3 ]; then echo "[$LABEL] loop stops: failed at once (environment) or three times in a row"; exit 3; fi
    fi
  done
done
echo "[$LABEL] loop finished: $DONE tasks, $(date)"
