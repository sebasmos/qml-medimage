#!/bin/bash
# Finishing step of results/2026-11_noise_v3, run by hand on a login node after the arrays have ended:
# checks the parts, aggregates, writes checksums, commits only this folder's files and pushes.
# Usage: bash nz_finalize.sh "commit message"
set -euo pipefail
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
P=results/2026-11_noise_v3
WORK=${QNZ_WORK:-/orcd/pool/005/sebasmos/qnz_noise_v3_work}
LOCK=/orcd/pool/005/sebasmos/code/.qml_git.lock
cd "$CLONE"
NM=$(ls $WORK/parts/M_*.csv 2>/dev/null | wc -l); NK=$(ls $WORK/parts/K_*.csv 2>/dev/null | wc -l)
echo "M parts $NM of 60, K parts $NK of 60"
if [ "$NM" -ne 60 ] || [ "$NK" -ne 60 ]; then echo "INCOMPLETE: resubmit the missing array tasks (finished ones are skipped)"; [ "${FORCE:-0}" = 1 ] || exit 3; fi
"$PY" $P/nz_aggregate.py > $WORK/aggregate_last.log
(cd $WORK/parts && md5sum M_*.csv K_*.csv) > $P/parts_checksums.md5
FILES="RUNBOOK.md README.md REPRODUCE.md smoke_validation.md nz_run.py nz_aggregate.py nz_finalize.sh nz_job.sbatch nz_submit.sh all_replicates.csv per_seed.csv cell_summary.csv contrasts.csv reading_N1_noise_effect.csv reading_N2_parity.csv reading_N3_kernel_change.csv kernel_per_seed.csv repro_check.csv summary.md parts_checksums.md5"
[ -f $P/run_notes.md ] && FILES="$FILES run_notes.md"
cd $P
if grep -l $'\xe2\x80\x94' $FILES; then echo "em dash found in the files above"; exit 4; fi
md5sum $FILES > checksums.md5
md5sum -c --quiet checksums.md5
cd "$CLONE"
ADD=""; for f in $FILES checksums.md5; do ADD="$ADD $P/$f"; done
flock "$LOCK" bash -c "git add -f $ADD && git commit -q -m '${1:-noise_v3: results, readings N1 to N3, README, reproduce, checksums}' -- $ADD && git fetch -q origin && (git push -q origin main || (git pull --no-rebase --no-edit origin main && git push -q origin main))"
git log --oneline -1 -- $P
git status -sb | head -1
