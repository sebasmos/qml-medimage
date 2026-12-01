#!/bin/bash
# usage: bash f3_submit.sh DRAW [PREP_JOBID]   chains: 4 links per class (afterany), one control job, aggregation after the chains of this draw
D=$1; DEP=${2:+--dependency=afterok:$2}
ALL=""
for C in 0 1; do
  J=$(sbatch --parsable $DEP --export=ALL,DRAW=$D,CLS=$C --job-name=F3_exact_d${D}c${C} exact.sbatch); ALL="$ALL:$J"
  for L in 2 3 4; do J=$(sbatch --parsable --dependency=afterany:$J --export=ALL,DRAW=$D,CLS=$C --job-name=F3_exact_d${D}c${C} exact.sbatch); done
  ALL="$ALL:$J"
done
K=$(sbatch --parsable $DEP --export=ALL,DRAW=$D control.sbatch); echo draw $D control $K chains-last $ALL
sbatch --parsable --dependency=afterany${ALL}:$K --job-name=F3_agg_d$D agg.sbatch
