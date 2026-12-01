#!/bin/bash
# make_task_nodes.sh: node, CPU model, settings and OpenBLAS kernel of every production array task of the
# wide-grid run, read from the SLURM logs of the array job ids given as arguments (one line per array task
# and job; an array task runs three units).
# usage: bash results/2026-11_scale_v3_widegrid/make_task_nodes.sh <job id> [<job id> ...] > results/2026-11_scale_v3_widegrid/task_nodes.csv
LOGS=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs
echo "array_task,job,units,host,cpu,openblas_kernel,numpy_avx512_paths,exit"
for J in "$@"; do
  for f in "$LOGS"/wide_"${J}"_*.log; do
    [ -f "$f" ] || continue
    awk -v job="$J" '
      /^task=/ {for (i = 1; i <= NF; i++) {if ($i ~ /^task=/) t = substr($i, 6); if ($i ~ /^host=/) h = substr($i, 6); if ($i ~ /^units=/) u = substr($i, 7)}}
      /^cpu: / {c = $0; sub(/^cpu: /, "", c); sub(/; avx512f.*/, "", c); gsub(/,/, " ", c); n = ($0 ~ /NPY_DISABLE_CPU_FEATURES=AVX512/) ? "off" : "none on this node"}
      /^openblas kernel: / {k = substr($0, 18); gsub(/[^A-Za-z0-9,]/, "", k); gsub(/,/, "+", k)}
      /^exit=/ {split($1, a, "="); e = a[2]}
      END {print t "," job "," u "," h "," c "," k "," n "," e}' "$f"
  done
done | sort -t, -k1,1n -k2,2n
