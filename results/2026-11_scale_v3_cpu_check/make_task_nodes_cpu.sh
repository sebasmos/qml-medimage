#!/bin/bash
# make_task_nodes_cpu.sh: side, node, CPU model, settings and OpenBLAS kernels of every production array
# task of the CPU-type check, read from the SLURM logs of the array job ids given as arguments (one line
# per array task and job; an array task runs three units).
# usage: bash results/2026-11_scale_v3_cpu_check/make_task_nodes_cpu.sh <job id> [<job id> ...] > results/2026-11_scale_v3_cpu_check/task_nodes_cpu.csv
LOGS=/orcd/pool/005/sebasmos/qsc3_scale_v3_widegrid/logs
echo "array_task,job,side,units,host,cpu,openblas_coretype_setting,numpy_avx512_paths,kernels_numpy_scipy,exit"
for J in "$@"; do
  for f in "$LOGS"/cpu_"${J}"_*.log; do
    [ -f "$f" ] || continue
    awk -v job="$J" '
      /^task=/ {for (i = 1; i <= NF; i++) {if ($i ~ /^task=/) t = substr($i, 6); if ($i ~ /^host=/) h = substr($i, 6); if ($i ~ /^units=/) u = substr($i, 7); if ($i ~ /^side=/) s = substr($i, 6); if ($i ~ /^host=/ && $0 ~ /exit 99/) e = "99 (node of another type)"}}
      /^cpu: / {c = $0; sub(/^cpu: /, "", c); sub(/; avx512f.*/, "", c); gsub(/,/, " ", c); o = $0; sub(/.*OPENBLAS_CORETYPE=/, "", o); sub(/;.*/, "", o); n = $0; sub(/.*numpy AVX-512 paths: /, "", n)}
      /^openblas kernels/ {k = $0; sub(/.*: /, "", k)}
      /^exit=/ {split($1, a, "="); e = a[2]}
      END {print t "," job "," s "," u "," h "," c "," o "," n "," k "," e}' "$f"
  done
done | sort -t, -k3,3 -k1,1n -k2,2n
