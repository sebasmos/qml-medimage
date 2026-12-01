#!/bin/bash
# Checksums of the tracked files of this folder (everything tracked except checksums.md5 itself). Run in this folder.
cd "$(dirname "$0")" || exit 1
md5sum $(ls RUNBOOK.md REPRODUCE.md README.md paper_sentence.md jobs_submitted.txt flq_kernels.py flq_run.py flq_gate.py flq_aggregate.py flq_recount.py \
  flq_readme.py flq_verify.py flq_stage4.py flq_stage4_agg.py flq_stage4_recount.py flq_svcheck.py units_stage4.txt s4_tasks.txt flq_cpu.sbatch flq_gpu.sbatch flq_checksums.sh units_smoke.txt units_smoke_s0.txt units_prod.txt units_conc.txt gate_tasks.txt agg_tasks.txt flq_multi.sbatch gpu_tasks_a.txt gpu_tasks_b.txt work_tasks.txt verify_tasks.txt outage_check.csv outage_check_2.csv per_seed.csv series.csv decision.json \
  concentration.csv edge_shares.csv extension.csv picks.csv kernel_checks.csv cap_counts.csv cost.csv gates.csv smoke_reproduction.csv smoke_perceptron.csv \
  smoke_units.csv recount.csv growth_paired.csv perceptron_ladder.csv incident_check_0510.csv stage4_per_unit.csv stage4_screen.csv stage4_decision.json stage4_recount.csv stage4_vs_run10.csv sv_spot_check.csv task_size.csv 2>/dev/null) > checksums.md5
md5sum -c --quiet checksums.md5 && echo "checksums OK ($(wc -l < checksums.md5) tracked files)"
