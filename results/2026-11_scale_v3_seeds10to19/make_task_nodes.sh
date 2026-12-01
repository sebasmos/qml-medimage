#!/bin/bash
# make_task_nodes.sh: node, CPU model and OpenBLAS kernel of every production task of seeds 10 to 19, read
# from the SLURM logs of the array job ids given as arguments (one line per task and job).
# usage: bash results/2026-11_scale_v3_seeds10to19/make_task_nodes.sh <job id> [<job id> ...] > task_nodes.csv
LOGS=/orcd/pool/005/sebasmos/qsc3_scale_v3_s10to19/logs
echo "task,job,host,cpu,openblas_kernel,exit"
for J in "$@"; do
  for f in "$LOGS"/scale_"${J}"_*.log; do
    [ -f "$f" ] || continue
    awk -v job="$J" '
      /^task=/ {for (i = 1; i <= NF; i++) {if ($i ~ /^task=/) t = substr($i, 6); if ($i ~ /^host=/) h = substr($i, 6)}}
      /^cpu: / {c = substr($0, 6); gsub(/,/, " ", c)}
      /^openblas kernel: / {k = substr($0, 18); gsub(/[^A-Za-z0-9,]/, "", k); gsub(/,/, "+", k)}
      /^exit=/ {split($1, a, "="); e = a[2]; gsub(/,/, "+", e)}
      END {print t "," job "," h "," c "," k "," e}' "$f"
  done
done | sort -t, -k1,1n -k2,2n
