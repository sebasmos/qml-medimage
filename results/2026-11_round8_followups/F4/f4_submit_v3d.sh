#!/bin/bash
# F4 v3d production submit lines (RUNBOOK_F4.md Amendment 3d).  Run from this folder, only after grids_v3.json and pilot_echo.json are committed and pushed.
# foldpin (CPU, nodes known to give the stored split) -> kernels (one a100) -> fits array 0-79 (CPU, two links, the second resumes)
# (smoke: one small task through the worker path into a folder outside the clone, as soon as its fits are done)
# -> two workers side by side (one a100 each, shared claims) -> aggregation (CPU, no git); a resume worker link and a second aggregation follow in case of a time limit.
# At most 2 GPUs at any time.  Job ids are appended to submitted_jobs_v3d.txt.
cd "$(dirname "$0")"
[ -f grids_v3.json ] || { echo "grids_v3.json missing"; exit 1; }
J=f4_job_v3d.sbatch
G="--gres=gpu:a100:1 --cpus-per-task=32 --mem=96G"
OKN="node1375|node1376|node1379|node1382|node1383|node1391|node1620|node1900|node2515|node3009|node3102|node3619|node4009|node4117|node4901|node3900"
F=$(sbatch --parsable --job-name=F4_foldpin --constraint="$OKN" --cpus-per-task=8 --mem=48G --time=02:00:00 $J foldpin); echo foldpin $F
K=$(sbatch --parsable --job-name=F4_k_prod $G --time=02:00:00 --dependency=afterok:$F $J kernels prod); echo kernels $K
A=$(sbatch --parsable --job-name=F4_fit_prod --array=0-79 --dependency=afterok:$K $J fits prod); echo fits $A
S=$(sbatch --parsable --job-name=F4_smoke $G --time=00:40:00 --dependency=afterok:${A}_79 $J smoke); echo smoke $S
B=$(sbatch --parsable --job-name=F4_fit2_prod --array=0-79 --dependency=afterany:$A $J fits prod); echo fits2 $B
W1=$(sbatch --parsable --job-name=F4_work_a $G --time=04:00:00 --dependency=afterany:$B $J worker); echo worker_a $W1
W2=$(sbatch --parsable --job-name=F4_work_b $G --time=04:00:00 --dependency=afterany:$B $J worker); echo worker_b $W2
AG=$(sbatch --parsable --job-name=F4_agg_v3d --cpus-per-task=4 --mem=32G --time=02:00:00 --dependency=afterany:$W1:$W2 $J agg); echo agg $AG
W3=$(sbatch --parsable --job-name=F4_work_c $G --time=04:00:00 --dependency=afterany:$W1:$W2 $J worker); echo worker_c $W3
AG2=$(sbatch --parsable --job-name=F4_agg2_v3d --cpus-per-task=4 --mem=32G --time=02:00:00 --dependency=afterany:$W3 $J agg); echo agg2 $AG2
echo "$(date '+%F %T') foldpin $F kernels $K fits $A smoke $S fits2 $B worker_a $W1 worker_b $W2 agg $AG worker_c $W3 agg2 $AG2" >> submitted_jobs_v3d.txt
