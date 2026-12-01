#!/bin/bash
# After the aggregation of draw 0 (amendment 4): make sure the F3 outcome is pushed, then update the index text and the S6 note, regenerate the index, commit, push.
cd "$(dirname "$0")"; PY=/home/sebasmos/orcd/pool/envs/qml-embed/bin/python
[ -f private/draw0/exact_x0.npz ] && [ -f private/draw0/exact_x1.npz ] || { echo "draw 0 not finished"; exit 0; }
grep -q "^| 0 |" README_F3.md || bash f3_finalize.sh
cd ../../..; F=results/2026-11_round8_followups/F3; S=results/2026-11_method_larger_n/S6
(
  flock -w 3000 9 || { echo "repository lock not obtained"; exit 1; }
  $PY $F/f3_after_draw0.py || exit 1
  P="results/tools/make_index.py results/tools/checksums.md5 $S/README_S6.md $S/checksums.md5"
  git add -f $P; git commit -q -m "F3 second selection seed finished: status and reading in the index script, dated note in README_S6, checksum lines" -- $P 2>&1 | tail -1
  if python3 results/tools/make_index.py >/dev/null 2>&1; then
    git add -f results/INDEX.md; git commit -q -m "results/INDEX.md regenerated after the second selection seed of F3" -- results/INDEX.md 2>&1 | tail -1
  else echo "make_index.py reports a problem (see make_index.py --check), INDEX.md not regenerated"; fi
  for t in 1 2 3 4 5 6; do
    git fetch -q origin; git push -q origin HEAD:main 2>&1 | tail -1
    [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] && { echo pushed; break; }
    git pull -q --no-rebase --no-edit origin main 2>&1 | tail -1; sleep $((10 + RANDOM % 20))
  done
) 9>>/orcd/pool/005/sebasmos/code/.qml_git.lock
git log --oneline | head -2 | cut -c1-120
