#!/bin/bash
# nza_submit.sh -- exact submission lines of results/2026-11_noise_v3_all_rows (run from a login node).
#   smoke (before production; see nza_smoke.sbatch):
#     sbatch results/2026-11_noise_v3_all_rows/nza_smoke.sbatch
#     sbatch --array=0 --cpus-per-task=8 --time=00:30:00 --job-name=QSEC_nza_timing --export=ALL,MODE=timing results/2026-11_noise_v3_all_rows/nza_smoke.sbatch
#   production (this script): one job per unit: the kernel entries of the base level, then the fits, on one
#     node, as the stored run.  (nza_job.sbatch can also run the two stages as separate jobs, STAGE=chunks and
#     STAGE=fits; that is not used.)
# LEVELS may hold a comma (a later run with more levels), so the variables go through the environment and not
# through the --export list.
set -euo pipefail
cd /orcd/pool/005/sebasmos/code/QML-MedImage-draft
P=results/2026-11_noise_v3_all_rows
mkdir -p /orcd/pool/005/sebasmos/qsec_runs/noise_v3_all_rows/logs
ARR=${ARR:-20-29,50-59}
export LEVELS=${LEVELS:-base}
B=$(STAGE=all sbatch --parsable --export=ALL --job-name=QSEC_nza_base --array=$ARR $P/nza_job.sbatch)
echo "$(date '+%F %T') array $ARR levels $LEVELS: one job per unit (kernel entries, then fits) $B" | tee -a $P/jobs_submitted.txt
