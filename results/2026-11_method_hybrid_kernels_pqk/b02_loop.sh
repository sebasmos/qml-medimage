#!/bin/bash
# One task loop of the B02a / B01b CPU workers (copy of the pattern of ent_loop.sh: lock directories, skip finished outputs, deadline, stop after two failures).
# Usage: bash -l b02_loop.sh KIND LABEL DEADLINE_EPOCH     KIND = b02 (tasks_b02.tsv, run_b.py, parts_b02) or b01b (tasks_b01b.tsv, run_b01b.py, parts_b01b_<ctrl>)
KIND=${1:-b02}; LABEL=${2:-L}; DEADLINE=${3:-0}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk || exit 2
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
export OMP_NUM_THREADS=${B_THREADS:-4} OPENBLAS_NUM_THREADS=${B_THREADS:-4} MKL_NUM_THREADS=${B_THREADS:-4}
TF=tasks_${KIND}.tsv; N=$(wc -l < $TF)
mkdir -p locks_$KIND parts_b02 parts_b01b_c12 parts_b01b_c7m
DONE=0; FAILS=0
echo "[$LABEL] start $(date) host=$(hostname) kind=$KIND tasks=$N deadline=$DEADLINE"
finished() {   # $1 = task line number: 0 if every seed output exists
  local f seeds s0 s1 s
  if [ "$KIND" = b02 ]; then
    read MODEL Q SEEDS LAB PLANTED NT DR < <(sed -n "${1}p" $TF); seeds=$SEEDS
    s0=${seeds%-*}; s1=${seeds#*-}
    for s in $(seq $s0 $s1); do [ -f parts_b02/res_${MODEL}_q${Q}_${LAB}_${PLANTED}_n${NT}_d${DR}_s${s}.csv ] || return 1; done
  else
    read CTRL SEEDS < <(sed -n "${1}p" $TF)
    s0=${SEEDS%-*}; s1=${SEEDS#*-}
    for s in $(seq $s0 $s1); do [ -f parts_b01b_${CTRL}/res_fmnist_coat_pullover_q64_public_n0_d0_s${s}.csv ] || return 1; done
  fi
  return 0
}
for PASS in 1 2; do
  for T in $(seq 1 $N); do
    if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[$LABEL] deadline reached"; break 2; fi
    finished $T && continue
    L=locks_$KIND/t${T}.lock
    if [ -d "$L" ] && [ -n "$(find "$L" -maxdepth 0 -mmin +90)" ]; then rmdir "$L" 2>/dev/null; fi
    mkdir "$L" 2>/dev/null || continue
    T0=$(date +%s)
    if [ "$KIND" = b02 ]; then
      read MODEL Q SEEDS LAB PLANTED NT DR < <(sed -n "${T}p" $TF)
      echo "[$LABEL] task=$T $MODEL q=$Q seeds=$SEEDS label=$LAB start=$(date +%T)"
      python -u run_b.py compute --model "$MODEL" --q "$Q" --seeds $SEEDS --label "${LAB//_/ }" --planted $PLANTED --ntrain $NT --draw $DR --out parts_b02
    else
      read CTRL SEEDS < <(sed -n "${T}p" $TF)
      echo "[$LABEL] task=$T ctrl=$CTRL seeds=$SEEDS start=$(date +%T)"
      python -u run_b01b.py compute --ctrl $CTRL --q 64 --seeds $SEEDS --out parts_b01b_$CTRL
    fi
    RC=$?; EL=$(( $(date +%s) - T0 ))
    if finished $T; then DONE=$((DONE + 1)); FAILS=0; echo "[$LABEL] task=$T done in ${EL}s"; else
      rmdir "$L" 2>/dev/null; echo "[$LABEL] task=$T FAILED rc=$RC after ${EL}s"
      FAILS=$((FAILS + 1))
      if [ "$EL" -lt 20 ] || [ "$FAILS" -ge 2 ]; then echo "[$LABEL] loop stops: failed at once (environment) or twice in a row (code fault)"; exit 3; fi
    fi
  done
done
echo "[$LABEL] loop finished: $DONE tasks, $(date)"
