#!/bin/bash
# qcp_rescue.sh UNITS_FILE STAGE MINUTES JOBID [JOBID ...]: among the running tasks of the named single-unit arrays
# (qcp_units.sbatch), finds those that have run for more than MINUTES minutes without a log file or with an empty
# log, cancels each by its job id, adds its node to the exclusion list and submits its unit again as a
# new single-unit job if the unit has no part file of stage STAGE. Prints one line per rescued task.
# The job ids are given by the caller (an array id or single task ids); nothing is selected by name or pattern.
D=/orcd/pool/005/sebasmos/code/QML-MedImage-draft/results/2026-11_favourable_regime_comparators_mlp
W=/orcd/pool/005/sebasmos/qcp_mlp_work
UF=$1; K=$2; MIN=$3; shift 3
LS_medsiglip_448=medsiglip-448-v2; LS_rad_dino=rad-dino
JOBS=$(echo "$@" | tr ' ' ',')
squeue -j $JOBS -h -t RUNNING -o "%i %M %N %j %K" </dev/null | while read j m n name idx; do
  mins=$(echo $m | awk -F: '{ if (NF==3) print $1*60+$2; else if (NF==2) print $1; else print 0 }')
  [ "$mins" -lt "$MIN" ] && continue
  f=$D/logs/${name}_${j}.out
  l=0; [ -f $f ] && l=$(wc -l < $f)
  [ "$l" -gt 0 ] && continue    # a job that has written its header line is running; only a job without any log line is replaced
  ufile=$(scontrol show job $j </dev/null | tr ',' '\n' | grep -m1 "UNITS_FILE=" | sed 's/.*UNITS_FILE=//')
  [ -z "$ufile" ] && ufile=$UF
  u=$(sed -n "$((idx + 1))p" $ufile)
  mdl=${u%%:*}; rest=${u#*:}; q=${rest%%:*}; s=${rest#*:}
  lab=$mdl; [ "$mdl" = medsiglip-448 ] && lab=medsiglip-448-v2
  if [ "$DRY" = 1 ]; then echo "stalled: $j $n $m $u"; continue; fi    # DRY=1 lists the stalled tasks and changes nothing
  scancel $j </dev/null
  grep -q "$n" $W/exclude_all.txt || sed -i "s/$/,$n/" $W/exclude_all.txt
  if [ -f $D/parts/unit/${lab}_bsp_r2_q${q}_s${s}_k${K}.csv ]; then echo "$j ($n, $m, $u): cancelled, unit already has stage $K"; continue; fi
  echo "$u" > $W/units_rescue_${j}.txt
  NEW=$(cd $D && sbatch --parsable --job-name=$name --exclude=$(cat $W/exclude_all.txt) --array=0-0 --export=ALL,UNITS_FILE=$W/units_rescue_${j}.txt qcp_units.sbatch </dev/null)
  echo "$name $j (unit $u, $n): no output after $m, cancelled by job id; the unit submitted again as $name $NEW with that node excluded" | tee -a $D/jobs_submitted.txt
  [ -n "$IDFILE" ] && echo "$NEW" >> "$IDFILE"    # list of the job ids of this round, kept by the caller
done
