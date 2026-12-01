#!/bin/bash
# F4b submit lines (RUNBOOK_F4b.md).  Run from this folder.
#   bash f4b_submit.sh smoke    smoke test (one GPU) and a read-only node check on a node of the type that gave the stored F4 partition
#   bash f4b_submit.sh prod     only after the smoke test passed and RUNBOOK_F4b.md is pushed:
#                               foldpin (CPU, node of the other type) -> second node check; kernels of the two new points (one GPU);
#                               fits p2 (10 worker loops, every cell) and fits p1 (2 worker loops, new points only); scoring of the four variants (one GPU); aggregation
# At most one GPU at a time: the scoring job waits for the kernels job.  Job ids are appended to submitted_jobs.txt.
cd "$(dirname "$0")"
J=f4b_job.sbatch; L=logs; mkdir -p $L
G="--partition=mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 --cpus-per-task=32 --mem=96G"
CPU="--partition=mit_normal,mit_preemptable"
# nodes that gave the stored partition of F4 (f4_submit_v3d.sh) and nodes that failed its signature check in the F4 fit logs (the other type)
P1N="node1375|node1376|node1379|node1382|node1383|node1391|node1620|node1900|node2515|node3009|node3102|node3619|node4009|node4117|node4901|node3900"
P2N="node1295|node1313|node1334|node1342|node1343|node1399|node1401|node1413|node1414|node2008|node2010|node2024|node2102|node2304|node2410|node2428|node2600|node2602|node3628|node4309"
if [ "$1" = "smoke" ]; then
  S=$(sbatch --parsable --job-name=QE7_smoke $G --time=01:00:00 --output=$L/%x_%j.out $J smoke); echo smoke $S
  N=$(sbatch --parsable --job-name=QE7_nodechk1 --partition=mit_preemptable --constraint="$P1N" --cpus-per-task=8 --mem=48G --time=01:00:00 --output=$L/%x_%j.out $J nodecheck); echo nodecheck $N
  echo "$(date '+%F %T') smoke $S nodecheck_p1 $N" >> submitted_jobs.txt
elif [ "$1" = "prod" ]; then
  [ -f grids_g0.json ] && [ -f grids_g1.json ] || { echo "grid files missing"; exit 1; }
  /home/sebasmos/orcd/pool/envs/qml-embed/bin/python f4b_run.py seedcache || exit 1
  F=$(sbatch --parsable --job-name=QE7_foldpin --partition=mit_preemptable --constraint="$P2N" --cpus-per-task=8 --mem=48G --time=01:00:00 --output=$L/%x_%j.out $J foldpin); echo foldpin $F
  K=$(sbatch --parsable --job-name=QE7_kern $G --time=01:30:00 --output=$L/%x_%j.out $J kernels); echo kernels $K
  # fits as worker loops (Amendment 2): 10 jobs for p2 (every cell) and 2 for p1 (new points only), each takes the tasks I with I mod N = K
  A=""; for k in $(seq 0 9); do A="$A:$(sbatch --parsable --job-name=QE7_fit_p2 $CPU --cpus-per-task=32 --mem=64G --time=06:00:00 --dependency=afterok:$F:$K --output=$L/%x_%j.out $J fitloop p2 $k 10)"; done; echo fits_p2 $A
  B=""; for k in 0 1; do B="$B:$(sbatch --parsable --job-name=QE7_fit_p1 $CPU --cpus-per-task=32 --mem=64G --time=03:00:00 --dependency=afterok:$K --output=$L/%x_%j.out $J fitloop p1 $k 2)"; done; echo fits_p1 $B
  W=$(sbatch --parsable --job-name=QE7_work $G --time=04:00:00 --dependency=afterany${A}${B} --output=$L/%x_%j.out $J workers); echo workers $W
  AG=$(sbatch --parsable --job-name=QE7_agg $CPU --cpus-per-task=4 --mem=32G --time=01:00:00 --dependency=afterok:$W --output=$L/%x_%j.out $J agg); echo agg $AG
  echo "$(date '+%F %T') foldpin $F kernels $K fits_p2 $A fits_p1 $B workers $W agg $AG" >> submitted_jobs.txt
else
  echo "usage: bash f4b_submit.sh smoke|prod"; exit 2
fi
