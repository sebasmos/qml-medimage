#!/bin/bash
# es_submit.sh -- exact submission lines of results/2026-11_echo_new_splits (run on a login node).
#   bash es_submit.sh smoke                      stored cell (gender, vjepa2-vitl, both feature sizes) on the stored split, seed 2026
#   bash es_submit.sh pipeline <seed> [<seed> ...]
#        production: per seed  kernels (one GPU) -> fits array 0-7 (CPU) -> worker (one GPU), with dependencies
#        that keep at most 2 GPU jobs running and at most three splits of tuning Gram matrices on disk.
# Job ids are appended to jobs_submitted.txt of this folder.
set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_echo_new_splits
BASE=/orcd/pool/005/sebasmos/qsec_runs/echo_new_splits
mkdir -p $BASE/logs
J=es_job.sbatch
GPU="--partition=mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 --cpus-per-task=16 --mem=64G"
[ -f grids_frozen_F4.json ] || { echo "grids_frozen_F4.json missing"; exit 1; }
cmp -s grids_frozen_F4.json ../2026-11_round8_followups/F4/grids_v3.json || { echo "frozen grid differs from the F4 grid"; exit 1; }
if [ "$1" = smoke ]; then
  S=$BASE/smoke_split2026; mkdir -p $S/folds
  for d in full 128; do cp -n /orcd/pool/005/sebasmos/f4_scale/folds/echo_gender_vjepa2-vitl_${d}_full_0.npz $S/folds/; done
  C=$(sbatch --parsable --job-name=QSEC_es_splitcheck --cpus-per-task=4 --mem=32G --time=00:30:00 $J splitcheck split_summary.csv)
  # the cell name holds a comma, so the three variables go through the environment and not through the --export list
  export ES_SPLIT=2026 ES_TAG=smoke_split2026 ES_ONLY=gender,vjepa2-vitl
  EX="--export=ALL"
  K=$(sbatch --parsable --job-name=QSEC_es_smoke_k $GPU --time=00:40:00 "$EX" $J kernels)
  A=$(sbatch --parsable --job-name=QSEC_es_smoke_fit --array=0-1 --output=$BASE/logs/%x_%A_%a.out --dependency=afterok:$K "$EX" $J fits)
  W=$(sbatch --parsable --job-name=QSEC_es_smoke_w $GPU --time=01:30:00 --dependency=afterany:$A "$EX" $J worker)
  Q=$(sbatch --parsable --job-name=QSEC_es_smoke_chk --cpus-per-task=4 --mem=32G --time=00:30:00 --dependency=afterok:$W "$EX" $J smokecheck)
  echo "$(date '+%F %T') smoke: splitcheck $C kernels $K fits $A worker $W smokecheck $Q" | tee -a jobs_submitted.txt
elif [ "$1" = pipeline ]; then
  # production: for each seed in turn  kernels (one GPU) -> fits array 0-7 (CPU) -> worker (one GPU).
  # A kernels job waits for the kernels job of the seed before it and for the worker three seeds back; a worker waits
  # for its fits and for the worker of the seed before it.  So at most one kernels job and one worker run at a time
  # (2 GPUs) and at most three splits have their tuning Gram matrices on disk (about 130 GB).
  shift; PK=""; i=0; declare -a WS
  for s in "$@"; do
    D=""; [ -z "$PK" ] || D="afterany:$PK"
    if [ $i -ge 3 ]; then D="${D:+$D,}afterany:${WS[$((i - 3))]}"; fi
    K=$(sbatch --parsable --job-name=QSEC_es_k_$s $GPU --time=00:40:00 ${D:+--dependency=$D} --export=ALL,ES_SPLIT=$s $J kernels)
    A=$(sbatch --parsable --job-name=QSEC_es_fit_$s --partition=mit_normal,mit_preemptable --array=0-7 --output=$BASE/logs/%x_%A_%a.out --dependency=afterok:$K --export=ALL,ES_SPLIT=$s $J fits)
    DW="afterany:$A"; [ $i -eq 0 ] || DW="$DW,afterany:${WS[$((i - 1))]}"
    W=$(sbatch --parsable --job-name=QSEC_es_w_$s $GPU --time=01:30:00 --dependency=$DW --export=ALL,ES_SPLIT=$s $J worker)
    echo "$(date '+%F %T') split $s: kernels $K fits $A worker $W" | tee -a jobs_submitted.txt
    PK=$K; WS[$i]=$W; i=$((i + 1))
  done
else
  echo "usage: es_submit.sh smoke | pipeline <seed> ..."; exit 2
fi
