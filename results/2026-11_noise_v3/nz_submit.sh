#!/bin/bash
# Exact submission lines of results/2026-11_noise_v3 (run from the clone root on a login node).
# 1) smoke, before production (output in WORK/smoke, never read by the aggregator):
#    sbatch --array=0 --time=01:00:00 --job-name=QNZ_val4 --export=ALL,EXTRA="--validate --q 4" results/2026-11_noise_v3/nz_job.sbatch
#    sbatch --array=0 --time=01:00:00 --job-name=QNZ_val6 --export=ALL,EXTRA="--validate --q 6" results/2026-11_noise_v3/nz_job.sbatch
#    sbatch --array=0 --time=01:00:00 --job-name=QNZ_val8 --export=ALL,EXTRA="--validate --q 8" results/2026-11_noise_v3/nz_job.sbatch
#    sbatch --array=30 --time=01:00:00 --job-name=QNZ_smoke --export=ALL,EXTRA=--smoke results/2026-11_noise_v3/nz_job.sbatch
# 2) production: 60 tasks in three arrays (q 4, q 6 with 8 CPUs; q 8 with 16 CPUs)
set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
mkdir -p /orcd/pool/005/sebasmos/qnz_noise_v3_work/logs
J4=$(sbatch --parsable --job-name=QNZ_q4 --array=0-9,30-39 results/2026-11_noise_v3/nz_job.sbatch)
J6=$(sbatch --parsable --job-name=QNZ_q6 --array=10-19,40-49 results/2026-11_noise_v3/nz_job.sbatch)
J8=$(sbatch --parsable --job-name=QNZ_q8 --array=20-29,50-59 --cpus-per-task=16 results/2026-11_noise_v3/nz_job.sbatch)
echo "q4=$J4 q6=$J6 q8=$J8"
