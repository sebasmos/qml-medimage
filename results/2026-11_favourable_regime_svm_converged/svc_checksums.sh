#!/bin/bash
# Checksums of the tracked files of this folder (everything tracked except checksums.md5 itself). Run in this folder.
cd "$(dirname "$0")" || exit 1
md5sum $(ls RUNBOOK.md REPRODUCE.md README.md paper_sentence.md jobs_submitted.txt svc_run.py svc_aggregate.py svc_combined.py svc_readme.py svc_recount.py \
  svc_profile_summary.py svc_unit.sbatch svc_agg.sbatch svc_aggtest.sbatch svc_checksums.sh profile_summary.csv per_seed.csv cap_counts.csv reproduction.csv arm_means.csv moves.csv \
  contrasts.csv by_q.csv best_classical_picks.csv decision.json recount.csv combined_per_seed.csv combined_contrasts.csv combined_by_q.csv combined_picks.csv \
  combined_history.csv combined.json parts_checksums.md5 2>/dev/null) > checksums.md5
md5sum -c --quiet checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked files)"
