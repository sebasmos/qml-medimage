#!/bin/bash
# One task loop of the F1 GPU worker (see fam_worker.sbatch). Usage: bash -l fam_loop.sh LABEL DEADLINE_EPOCH
# Walks the 120 tasks of follow-up F1 (seeds 0 to 19 x 6 cells = 2 encoders x q 64, 128, 256), skips finished ones and claims one with an atomic lock directory
# (a lock older than 30 minutes is stale: a preempted worker leaves its lock behind). It stops claiming tasks once DEADLINE_EPOCH has passed, and stops after
# two failures in a row or a failure within 30 s (a node that cannot run the simulator, or a code fault). Driver: $ENT_DRIVER (default run_entangling_tfi.py).
# A task is about one third GPU and two thirds single-threaded host work (SVM fits), so several loops share one GPU and one allocation.
LABEL=${1:-L}; DEADLINE=${2:-0}
cd /home/sebasmos/orcd/pool/code/quantum/_wt_hk/results/2026-11_method_hybrid_kernels_pqk || exit 2
module load miniforge/24.3.0-0
eval "$(conda shell.bash hook)" 2>/dev/null
conda activate qml-medimage
NV=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr "\n" ":")${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=${ENT_THREADS:-1} OPENBLAS_NUM_THREADS=${ENT_THREADS:-1} MKL_NUM_THREADS=${ENT_THREADS:-1}
MODELS=(medsiglip-448-v2 rad-dino); QS=(64 128 256)
mkdir -p locks_fam parts_fam
DONE=0; FAILS=0
echo "[$LABEL] start $(date) host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) threads=$OMP_NUM_THREADS driver=${ENT_DRIVER:-run_entangling_tfi.py} deadline=$DEADLINE"
for PASS in 1 2; do
  for T in $(seq 0 119); do
    if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -gt "$DEADLINE" ]; then echo "[$LABEL] deadline reached"; break 2; fi
    CELL=$((T % 6)); SEED=$((T / 6)); MODEL=${MODELS[$((CELL / 3))]}; Q=${QS[$((CELL % 3))]}
    RES=parts_fam/res_${MODEL}_q${Q}_s${SEED}.csv
    [ -f "$RES" ] && continue
    L=locks_fam/t${T}.lock
    if [ -d "$L" ] && [ -n "$(find "$L" -maxdepth 0 -mmin +30)" ]; then rmdir "$L" 2>/dev/null; fi
    mkdir "$L" 2>/dev/null || continue
    echo "[$LABEL] task=$T model=$MODEL q=$Q seed=$SEED start=$(date +%T)"
    T0=$(date +%s)
    python -u ${ENT_DRIVER:-run_entangling_tfi.py} compute --model "$MODEL" --q "$Q" --seeds $SEED --gpu --out parts_fam
    RC=$?
    EL=$(( $(date +%s) - T0 ))
    if [ -f "$RES" ]; then DONE=$((DONE + 1)); FAILS=0; echo "[$LABEL] task=$T done in ${EL}s"; else
      rmdir "$L" 2>/dev/null; echo "[$LABEL] task=$T FAILED rc=$RC after ${EL}s"
      FAILS=$((FAILS + 1))
      if [ "$EL" -lt 30 ] || [ "$FAILS" -ge 2 ]; then echo "[$LABEL] loop stops: failed at once (node cannot run the simulator) or twice in a row (code fault)"; exit 3; fi
    fi
  done
done
echo "[$LABEL] loop finished: $DONE tasks, $(date)"
