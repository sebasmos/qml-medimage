#!/bin/bash
# Submit lines of the same-node H200 series, as used on 14 Nov 2026. Run from this folder on a login node.
# Usage: bash submit.sh smoke | bash submit.sh prod [begin, default now+4hours]
set -eu
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_multigpu_h200_same_node
mkdir -p logs
case "${1:-}" in
  smoke)   # full loop structure (1, 4, 2 GPUs, three rounds) at 8 qubits and 12 points, 4 ranks sharing ONE GPU; tests the code path only
    R=""; for k in 1 2 3; do R="$R 1:8:12:$k 4:8:12:$k 2:8:12:$k"; done
    sbatch --job-name=QMG_smoke --gres=gpu:${2:-h200}:1 --time=00:20:00 --export=ALL,TAGP=smoke,ROOT=smoke,WANT=,RUNS="$R" run_x14.sbatch ;;
  prod)    # 18 runs: three rounds of 1 GPU (both configurations), 4 GPUs (both), 2 GPUs (both), in ONE allocation of 4 H200 on ONE node
    R=""; for k in 1 2 3; do R="$R 1:64:400:$k 1:128:200:$k 4:64:400:$k 4:128:200:$k 2:64:400:$k 2:128:200:$k"; done
    J=$(sbatch --parsable --begin=${2:-now+4hours} --job-name=QMG_h200x4 --gres=gpu:h200:4 --export=ALL,TAGP=h200,ROOT=out,WANT=H200,RUNS="$R" run_x14.sbatch)
    echo "4-GPU job $J"
    sbatch --dependency=afterany:$J finalize_x14.sbatch ;;
  *) echo "usage: bash submit.sh smoke|prod"; exit 1 ;;
esac
