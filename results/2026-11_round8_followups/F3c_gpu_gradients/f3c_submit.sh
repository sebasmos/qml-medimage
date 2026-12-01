#!/bin/bash
# Production chain of F3c.  bash f3c_submit.sh [JOBID_TO_WAIT_FOR]   (the F3 aggregation job of the second selection seed; RUNBOOK_F3c.md)
cd "$(dirname "$0")"; W=${1:-}; DEP=""; [ -n "$W" ] && DEP="--dependency=afterany:$W"
cap=$(sbatch --parsable --partition=mit_preemptable --gres=gpu:a100:1 $DEP f3c_cap.sbatch)
fast=$(sbatch --parsable --job-name=F3_e5_fast --time=06:00:00 --dependency=afterok:$cap --export=ALL,ARGS="fast" f3c_cpu.sbatch)
agg1=$(sbatch --parsable --job-name=F3_e5_agg1 --dependency=afterany:$fast f3c_agg.sbatch)
echo "cap $cap fast $fast agg1 $agg1"; last=""
for c in 0 1; do
  prev=$(sbatch --parsable --job-name=F3_e5_exact_d1c$c --dependency=afterok:$cap --export=ALL,ARGS="exact 1 $c" f3c_cpu.sbatch); ids=$prev
  for k in 2 3 4; do prev=$(sbatch --parsable --job-name=F3_e5_exact_d1c$c --dependency=afterany:$prev --export=ALL,ARGS="exact 1 $c" f3c_cpu.sbatch); ids="$ids $prev"; done
  echo "exact d1 c$c: $ids"; last="$last:$prev"
done
agg2=$(sbatch --parsable --job-name=F3_e5_agg2 --dependency=afterany$last f3c_agg.sbatch); echo "agg2 $agg2"
