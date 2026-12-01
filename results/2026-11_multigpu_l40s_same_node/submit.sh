#!/bin/bash
# Submit lines of the same-node L40S series, as used on 14 Nov 2026. Run from this folder on a login node.
# Usage: bash submit.sh smoke [gpu type, default l40s] | bash submit.sh prod [begin, default now+6hours] [deadline, default 2026-11-18T12:00:00]
set -eu
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_multigpu_l40s_same_node
mkdir -p logs
case "${1:-}" in
  smoke)   # full loop structure (1, 4, 2 GPUs, three rounds) at 8 qubits and 12 points, 4 ranks sharing ONE GPU; tests the code path only
    R=""; for k in 1 2 3; do R="$R 1:8:12:$k 4:8:12:$k 2:8:12:$k"; done
    sbatch --job-name=QE8_smoke --gres=gpu:${2:-l40s}:1 --time=00:20:00 --export=ALL,TAGP=smoke,ROOT=smoke,WANT=,RUNS="$R" run_l40s.sbatch ;;
  prod)    # 18 runs: three rounds of 1 GPU (both configurations), 4 GPUs (both), 2 GPUs (both), in ONE allocation of 4 L40S on ONE node
    R=""; for k in 1 2 3; do R="$R 1:64:400:$k 1:128:200:$k 4:64:400:$k 4:128:200:$k 2:64:400:$k 2:128:200:$k"; done
    J=$(sbatch --parsable --begin=${2:-now+6hours} --deadline=${3:-2026-11-18T12:00:00} --job-name=QE8_l40sx4 --gres=gpu:l40s:4 --export=ALL,TAGP=l40s,ROOT=out,WANT=L40S,RUNS="$R" run_l40s.sbatch)
    echo "4-GPU job $J"
    sbatch --dependency=afterany:$J finalize_l40s.sbatch ;;
  *) echo "usage: bash submit.sh smoke|prod"; exit 1 ;;
esac
