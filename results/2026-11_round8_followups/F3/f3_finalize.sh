#!/bin/bash
# aggregate, write README/checksums, commit only this folder, regenerate results/INDEX.md, merge origin, push (retry)
# Amendment 2 (14 Nov 2026, infrastructure only): every git step runs inside the shared repository lock, no lock file is removed.
cd "$(dirname "$0")"; python -u f3_aggregate.py && python -u f3_finalize.py || exit 1
cd ../../..; F=results/2026-11_round8_followups/F3
P="$F/README_F3.md $F/checksums.md5 $F/REPRODUCE.md $F/RUNBOOK_F3.md $F/results_f3.json $F/results_f3.csv $F/f3_finalize.py $F/f3_finalize.sh"
(
  flock -w 3000 9 || { echo "repository lock not obtained"; exit 1; }
  git add -f $P $F/logs/*.out
  git commit -q -m "F3: exact original GradMatch solver at N = 16,000, outcome and checksums" -- $P $F/logs 2>&1 | tail -1
  if python results/tools/make_index.py >/dev/null 2>&1; then
    git add results/INDEX.md; git commit -q -m "results/INDEX.md regenerated after the F3 finalisation" -- results/INDEX.md 2>&1 | tail -1
  else echo "make_index.py failed, INDEX.md not regenerated"; fi
  for t in 1 2 3 4 5 6; do
    git fetch -q origin; git push -q origin HEAD:main 2>&1 | tail -1
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && { echo pushed; break; }
    git pull -q --no-rebase --no-edit origin main 2>&1 | tail -1; sleep $((10 + RANDOM % 20))
  done
) 9>>/orcd/pool/005/sebasmos/code/.qml_git.lock
git log --oneline | head -2
