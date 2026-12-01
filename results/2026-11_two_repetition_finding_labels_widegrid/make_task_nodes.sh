#!/bin/bash
# make_task_nodes.sh: node, CPU model, CPU family and exit of every array task of the production jobs given as
# arguments, read from the SLURM logs (one line per array task and job; for a task that was requeued, its last
# execution). The node of every unit and arm is in unit_nodes.csv, written by analyze.py from the per-unit files.
# CPU families by CPU model as surveyed in results/2026-11_scale_v3_cpu_check (its RUNBOOK, survey of the node types).
# usage: bash results/2026-11_two_repetition_finding_labels_widegrid/make_task_nodes.sh <array job id> [<array job id> ...] \
#          > results/2026-11_two_repetition_finding_labels_widegrid/task_nodes.csv
LOGS=/orcd/pool/005/sebasmos/qfl_two_rep/logs
NAME=QFL_e2
family() {
  case "$1" in
    *"EPYC 7452"*|*"EPYC 7513"*|*"EPYC 7542"*|*"EPYC 7543"*|*"EPYC 7643"*|*"EPYC 7763"*) echo "haswell (AVX2)";;
    *"EPYC 9474F"*|*"EPYC 9575F"*|*"EPYC 9654"*|*6448Y*|*8462Y*|*8562Y*|*8568Y*|*8580*|*6767P*) echo "cooperlake (AVX-512 with BF16)";;
    *) echo "not surveyed";;
  esac
}
echo "array_task,job,round,host,cpu,family,limit_sec,start,exit"
for J in "$@"; do
  for f in "$LOGS"/${NAME}_"${J}"_[0-9]*.log; do
    case "$f" in *_a.log|*_b.log) continue;; esac
    [ -f "$f" ] || continue
    t=${f##*_}; t=${t%.log}
    line=$(grep -m1 "^task=" "$f")
    host=$(echo "$line" | sed -n 's/.* host=\([^ ]*\) .*/\1/p')
    start=$(echo "$line" | sed -n 's/.* start=\(.*\) commit=.*/\1/p')
    limit=$(echo "$line" | sed -n 's/.* limit=\([^ ]*\).*/\1/p')
    round=$(echo "$line" | sed -n 's/.*--round \([^ ]*\).*/\1/p')
    cpu=$(grep -h "host=$host cpu=" "${f%.log}_a.log" 2>/dev/null | tail -n 1 | sed 's/.* cpu=//' | tr ',' ' ')
    ex=$(grep "^exit=" "$f" | tail -n 1 | sed 's/^exit=\([^ ]*\) .*/\1/' | tr ',' '/')
    echo "$t,$J,$round,$host,$cpu,$(family "$cpu"),$limit,$start,${ex:-none}"
  done
done | sort -t, -k2,2n -k1,1n
