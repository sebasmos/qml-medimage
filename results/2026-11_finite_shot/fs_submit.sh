#!/bin/bash
# Exact submission lines of results/2026-11_finite_shot (run from the clone root on a login node).
# 1) smoke (one small task, 2 replicates, 2 shot counts, output in smoke/):
#    sbatch --array=0 --time=00:20:00 --job-name=QFS_smoke --export=ALL,TASKS="0 30 40 120",EXTRA=--smoke results/2026-11_finite_shot/fs_job.sbatch
#    (the smoke of 11 Nov ran as job 28731725 with the first version of fs_job.sbatch, one task per array index)
# 2) production array (32 jobs, 4 fs_run.py tasks each), then aggregation after it:
set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
mkdir -p results/2026-11_finite_shot/logs
ARR=$(sbatch --parsable results/2026-11_finite_shot/fs_job.sbatch)
AGG=$(sbatch --parsable --dependency=afterany:"$ARR" results/2026-11_finite_shot/fs_agg.sbatch)
echo "array=$ARR agg=$AGG"
