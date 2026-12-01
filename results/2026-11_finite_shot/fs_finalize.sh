#!/bin/bash
# Finishing step of results/2026-11_finite_shot, run by hand on a login node after the array and
# QFS_agg have ended: checks the parts, (re)aggregates if needed, writes README.md and checksums.md5,
# commits only this folder's files and pushes. Usage: bash fs_finalize.sh ["run notes for the README"]
set -euo pipefail
CLONE=/orcd/pool/005/sebasmos/code/QML-MedImage-draft
PY=/home/sebasmos/.conda/envs/qml-medimage/bin/python
P=results/2026-11_finite_shot
LOCK=/orcd/pool/005/sebasmos/code/.qml_git.lock
cd "$CLONE"
NS=$(ls $P/parts/S_*.csv 2>/dev/null | wc -l); NK=$(ls $P/parts/K_*.csv 2>/dev/null | wc -l)
echo "S parts $NS of 120, K parts $NK of 128"
if [ "$NS" -ne 120 ] || [ "$NK" -ne 128 ]; then echo "INCOMPLETE: resubmit fs_job.sbatch (finished tasks are skipped) or pass notes and set FORCE=1"; [ "${FORCE:-0}" = 1 ] || exit 3; fi
if [ ! -f $P/summary.md ] || [ -n "$(find $P/parts -name '*.csv' -newer $P/summary.md | head -1)" ]; then "$PY" $P/fs_aggregate.py; fi
"$PY" $P/fs_readme.py --notes "${1:-}"
FILES="RUNBOOK.md README.md REPRODUCE.md fs_run.py fs_aggregate.py fs_readme.py fs_finalize.sh fs_job.sbatch fs_agg.sbatch fs_submit.sh all_replicates.csv per_seed.csv cell_summary.csv contrasts.csv reading_R1_shot_tolerance.csv reading_R2_parity.csv reading_R3_identity.csv kernel_shots_per_seed.csv repro_check.csv summary.md"
cd $P
if grep -l $'\xe2\x80\x94' $FILES; then echo "em dash found in the files above"; exit 4; fi
ls -la $FILES | awk '{print $5, $9}'
md5sum $FILES > checksums.md5
cd "$CLONE"
ADD=""; for f in $FILES checksums.md5; do ADD="$ADD $P/$f"; done
flock "$LOCK" bash -c "git add -f $ADD && git commit -q -m 'finite_shot: results, readings R1 to R3, README, reproduce, checksums' -- $ADD && git fetch -q origin && (git push -q origin main || (git pull --no-rebase --no-edit origin main && git push -q origin main))"
git log --oneline -1 -- $P
git status -sb | head -1
