#!/bin/bash
# Checksums of the tracked files of this folder (everything tracked except checksums.md5 itself). Run in this folder.
cd "$(dirname "$0")" || exit 1
md5sum $(ls RUNBOOK.md REPRODUCE.md README.md paper_sentence.md jobs_submitted.txt fp_draws.py fp_draws.sbatch fp_run.py fp_unit.sbatch fp_aggregate.py fp_readme.py \
  fp_recount.py fp_agg.sbatch fp_checksums.sh outage_check.py fresh_pool_counts.json smoke_reproduction.csv per_unit.csv per_draw.csv contrasts.csv by_q.csv reference_range.csv picks.csv \
  fits.csv decision.json recount.csv parts_checksums.md5 2>/dev/null) > checksums.md5
md5sum -c --quiet checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked files)"
