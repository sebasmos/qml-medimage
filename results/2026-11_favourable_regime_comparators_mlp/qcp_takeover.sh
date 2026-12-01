#!/bin/bash
# qcp_takeover.sh JOBID STAGE TAG TASK [TASK ...]: cancels the named tasks of the array JOBID by their job ids and submits
# their units that have no part file of stage STAGE as single-unit jobs (qcp_units.sbatch). Used for tasks on slow nodes.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp
W=/orcd/pool/005/sebasmos/qcp_mlp_work
J=$1; K=$2; TAG=$3; shift 3
QS=(4 6 8 11 16); MS=(medsiglip-448 rad-dino); LS=(medsiglip-448-v2 rad-dino)
for t in "$@"; do scancel ${J}_${t}; done
for n in 1 2 3 4 5 6 7 8 9 10 11 12; do
  left=0; for t in "$@"; do [ -n "$(squeue -h -j ${J}_${t} -o %T 2>/dev/null)" ] && left=1; done
  [ $left = 0 ] && break; sleep 5
done
[ $left = 1 ] && { echo "a cancelled task is still in the queue, nothing submitted"; exit 1; }
F=$W/units_$TAG.txt; : > $F
for t in "$@"; do for a in 0 50 100 150; do
  i=$((t + a)); q=${QS[$((i / 40))]}; s=$(((i % 40) / 2)); m=$((i % 2))
  [ -f $D/parts/unit/${LS[$m]}_bsp_r2_q${q}_s${s}_k${K}.csv ] || echo "${MS[$m]}:$q:$s" >> $F
done; done
n=$(wc -l < $F); [ $n = 0 ] && { echo "no unit left"; exit 0; }
cd $D && NEW=$(sbatch --parsable ${XEXCL:+--exclude=$XEXCL} --array=0-$((n - 1)) --export=ALL,UNITS_FILE=$F qcp_units.sbatch)
echo "QCP_run $J: tasks $* cancelled by job id (slow node), their $n units without stage $K taken over by QCP_unit $NEW (array 0-$((n - 1)), one unit each)" >> $D/jobs_submitted.txt
tail -n 1 $D/jobs_submitted.txt
