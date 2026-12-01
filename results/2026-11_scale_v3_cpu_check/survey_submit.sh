#!/bin/bash
# survey_submit.sh: one survey job per hardware shape of the two partitions (login node, from the clone root).
# usage: bash results/2026-11_scale_v3_cpu_check/survey_submit.sh >> results/2026-11_scale_v3_cpu_check/survey_jobs.txt
HERE=results/2026-11_scale_v3_cpu_check
ALWAYS=$(tr , '|' < $HERE/exclude_always.txt)
sinfo -h -N -p mit_normal,mit_preemptable -o "%N %c/%m" | sort -u | grep -v -E "^($ALWAYS) " | awk '{n[$2] = n[$2] (n[$2] == "" ? "" : "|") $1; c[$2]++} END {for (s in n) print s, c[s], n[s]}' | sort -k2,2nr |
while read shape count nodes; do
  [ "$count" -ge 4 ] || continue          # shapes with fewer than four nodes are left out
  short=$(echo "$nodes" | cut -d'|' -f1-40)
  J=$(sbatch --parsable --partition=mit_preemptable --constraint="$short" --export=ALL,SHAPE=$shape $HERE/survey.sbatch)
  echo "QSC3w_survey $J shape $shape ($count nodes)"
done
