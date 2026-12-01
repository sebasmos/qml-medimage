#!/bin/bash
# Checksums of the tracked files of this folder (everything tracked except checksums.md5 itself). Run in this folder.
cd "$(dirname "$0")" || exit 1
md5sum $(ls RUNBOOK.md REPRODUCE.md README.md paper_sentence.md jobs_submitted.txt mlx_grid.py mlx_profile.py mlx_profile.sbatch mlx_cost.py mlx_aggregate.py \
  mlx_readme.py mlx_recount.py mlx_agg.sbatch mlx_checksums.sh cost_stage4.csv cost_stage4.json profile_summary.csv ladder.json decision.json edge_shares.csv \
  pick_shares.csv lead_widest_stage.csv smoke_stage3.csv recount.csv 2>/dev/null) > checksums.md5
md5sum -c --quiet checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked files)"
