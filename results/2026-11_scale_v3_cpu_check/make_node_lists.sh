#!/bin/bash
# make_node_lists.sh: results/2026-11_scale_v3_cpu_check.  Node lists for pinning jobs to a CPU family.
# The cluster has no Slurm feature for the CPU type.  The survey (survey_families.csv) gives the family of
# one node per hardware shape (CPU count and memory as sinfo prints them); every node of the two partitions
# is given the family of its shape.  Shapes the survey did not reach are in no list.
# Written: nodes_<family>.txt and exclude_for_<family>.txt for haswell, cooperlake and avx512 (cooperlake
# plus any shape that computes the skylakex values by itself), exclude_always.txt, node_shapes.csv.
# Every job still checks its own CPU at start.
# usage (login node, from the clone root): bash results/2026-11_scale_v3_cpu_check/make_node_lists.sh
HERE=results/2026-11_scale_v3_cpu_check
# nodes left out of every list: excluded by the stored sbatch (node1700, node1801) or seen on 20 Nov 2026 to hold a job without a log line
ALWAYS="node1700 node1801 node1632 node2610 node2635 node2805 node3006 node3207 node1702 node2303 node2009 node1921 node4102 node4103 $QSC3W_MORE_STALLED"
TMP=$(mktemp -d)
sinfo -h -N -p mit_normal,mit_preemptable -o "%N %c/%m" | sort -u > "$TMP/all0"
for n in $ALWAYS; do echo "$n"; done | sort -u > "$TMP/always"
awk 'NR == FNR {bad[$1] = 1; next} !($1 in bad)' "$TMP/always" "$TMP/all0" > "$TMP/all"
tail -n +2 "$HERE/survey_families.csv" | awk -F, '{print $1, $8}' | sort -u > "$TMP/shape_family0"
awk '{n[$1]++; k[$1] = $2} END {for (s in n) if (n[s] == 1) print s, k[s]}' "$TMP/shape_family0" | sort > "$TMP/shape_family"    # shapes with one family only
echo "shape_cpus/mem,family_in_the_survey,nodes_in_partitions" > "$HERE/node_shapes.csv"
awk '{print $2}' "$TMP/all" | sort | uniq -c | awk '{print $2, $1}' | sort > "$TMP/shape_count"
join -a 1 "$TMP/shape_count" "$TMP/shape_family" | awk '{print $1 "," ($3 == "" ? "not surveyed" : $3) "," $2}' >> "$HERE/node_shapes.csv"
for L in haswell cooperlake avx512; do
  if [ $L = avx512 ]; then awk '$2 == "cooperlake" || $2 == "skylakex" {print $1}' "$TMP/shape_family" > "$TMP/shapes"; else awk -v k=$L '$2 == k {print $1}' "$TMP/shape_family" > "$TMP/shapes"; fi
  awk 'NR == FNR {ok[$1] = 1; next} ($2 in ok) {print $1}' "$TMP/shapes" "$TMP/all" | paste -sd, > "$HERE/nodes_$L.txt"
  { awk 'NR == FNR {ok[$1] = 1; next} !($2 in ok) {print $1}' "$TMP/shapes" "$TMP/all"; cat "$TMP/always"; } | sort -u | paste -sd, > "$HERE/exclude_for_$L.txt"
  echo "$L: $(tr , '\n' < "$HERE/nodes_$L.txt" | grep -c .) nodes kept, $(tr , '\n' < "$HERE/exclude_for_$L.txt" | grep -c .) excluded"
done
paste -sd, "$TMP/always" > "$HERE/exclude_always.txt"
rm -f "$HERE/nodes_skylakex.txt" "$HERE/exclude_for_skylakex.txt"
rm -rf "$TMP"
