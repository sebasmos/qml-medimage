#!/bin/bash
# Checksums of the tracked files of this folder (everything tracked except checksums.md5 itself). Run in this folder.
cd "$(dirname "$0")" || exit 1
md5sum $(ls RUNBOOK.md REPRODUCE.md README.md paper_sentence.md jobs_submitted.txt s4_run.py s4_unit.sbatch s4_aggregate.py s4_readme.py s4_recount.py s4_agg.sbatch outage_check.py \
  s4_checksums.sh per_unit.csv perceptron_change.csv edge_shares.csv pick_shares.csv lead.csv smoke_stage3.csv decision.json recount.csv parts_checksums.md5 2>/dev/null) > checksums.md5
md5sum -c --quiet checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked files)"
